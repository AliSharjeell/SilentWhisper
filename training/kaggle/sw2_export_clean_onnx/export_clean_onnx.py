"""Export Silent Whisper 2 (Epoch 5 hybrid_v2_bnfix) to clean per-channel INT8 ONNX.

Excludes the final 5,049-class CTC and Attention output projections from INT8 quantization
so frame log-probs and decoder logits remain FP32-accurate while keeping model size compact
(~225 MB encoder + ~86 MB decoder) and fast (500+ WPM on laptop CPU).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

WORK_DIR = Path("/kaggle/working/sw2_export") if Path("/kaggle/working").exists() else Path("./sw2_export")
WORK_DIR.mkdir(parents=True, exist_ok=True)
REPO_DIR = Path("/tmp/auto_avsr") if Path("/kaggle/working").exists() else WORK_DIR / "auto_avsr"

HF_CKPT_REPO = "alisharjeell/silent-whisper-v2-checkpoints"
BASE_MODEL_REPO = "nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base"
TOKENS_URL = "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/tokens.json"


def get_hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    for p in [
        Path("/kaggle/input/sw2-hf-auth/hf_token.txt"),
        Path("/kaggle/input/datasets/alisharjeell/sw2-hf-auth/hf_token.txt"),
        Path.home() / ".cache/huggingface/token",
    ]:
        if p.is_file():
            tok = p.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return None


def bootstrap() -> None:
    pkgs = ["safetensors", "huggingface_hub", "onnx", "onnxruntime"]
    missing = []
    for p in pkgs:
        try:
            __import__(p)
        except ImportError:
            missing.append(p)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    if not REPO_DIR.exists():
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/mpc001/auto_avsr.git", str(REPO_DIR)]
        )


bootstrap()
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E
from huggingface_hub import HfApi, hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors.torch import load_file as load_safetensors
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.scaling = alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def merged_linear(self) -> nn.Linear:
        merged = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        with torch.no_grad():
            w = self.base.weight.float() + (self.lora_b.float() @ self.lora_a.float()) * self.scaling
            merged.weight.copy_(w)
            if self.base.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


class EncoderCTCExport(nn.Module):
    def __init__(self, e2e: E2E):
        super().__init__()
        self.frontend = e2e.frontend
        self.proj_encoder = e2e.proj_encoder
        self.encoder = e2e.encoder
        self.ctc_lo = e2e.ctc.ctc_lo

    def forward(self, video: torch.Tensor):
        h = self.frontend(video.transpose(1, 2))
        h = self.proj_encoder(h)
        enc, _ = self.encoder(h, None)
        log_probs = F.log_softmax(self.ctc_lo(enc), dim=-1).squeeze(0)
        return enc, log_probs


class DecoderStepExport(nn.Module):
    def __init__(self, e2e: E2E):
        super().__init__()
        self.decoder = e2e.decoder

    def forward(self, ys: torch.Tensor, memory: torch.Tensor):
        s = ys.size(1)
        idx = torch.arange(s, device=ys.device)
        ys_mask = (idx.unsqueeze(0) <= idx.unsqueeze(1)).unsqueeze(0)
        x = self.decoder.embed(ys)
        for layer in self.decoder.decoders:
            x, _, _, _ = layer(x, ys_mask, memory, None)
        x = self.decoder.after_norm(x[:, -1, :])
        return F.log_softmax(self.decoder.output_layer(x), dim=-1)


def find_head_nodes(onnx_path: Path, keywords: tuple[str, ...]) -> list[str]:
    model = onnx.load(str(onnx_path))
    excluded = []
    for node in model.graph.node:
        if node.op_type in ("MatMul", "Gemm"):
            text = " ".join([node.name, *node.input, *node.output]).lower()
            if any(k in text for k in keywords):
                excluded.append(node.name)
    return excluded


def main() -> None:
    token = get_hf_token()
    if token:
        os.environ["HF_TOKEN"] = token

    tokens = json.loads(urlopen(TOKENS_URL, timeout=30).read().decode("utf-8"))
    model = E2E(odim=len(tokens), modality="video", ctc_weight=0.25)

    # 1. Load base Auto-AVSR weights strictly
    base_p = hf_hub_download(BASE_MODEL_REPO, "model.safetensors")
    raw = load_safetensors(base_p)
    mapped = {}
    for k, v in raw.items():
        nk = k.removeprefix("vsr.")
        if nk.startswith("encoder.frontend."):
            nk = "frontend." + nk[len("encoder.frontend.") :]
        elif nk.startswith("encoder.embed.0."):
            nk = "proj_encoder." + nk[len("encoder.embed.0.") :]
        mapped[nk] = v
    model.load_state_dict(mapped, strict=True)

    # 2. Inject matching LoRA structure (r=16, alpha=16) and load Epoch 5 (best held-out test: 1,162 edits!)
    target_suffixes = ("linear_q", "linear_k", "linear_v", "linear_out", "w_1", "w_2")
    for m_name, mod in list(model.named_modules()):
        if not m_name.startswith(("encoder.encoders.", "decoder.decoders.")):
            continue
        for c_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and c_name in target_suffixes:
                setattr(mod, c_name, LoRALinear(child, rank=16, alpha=16.0))

    ckpt_p = hf_hub_download(HF_CKPT_REPO, "hybrid_v2_bnfix/checkpoint_latest.pt", token=token)
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    _missing, unexpected = model.load_state_dict(ckpt["trainable_state"], strict=False)
    print(f"[EXPORT] Loaded Epoch {ckpt.get('epoch')} step {ckpt.get('global_step')} | unexpected={len(unexpected)}", flush=True)
    assert len(unexpected) == 0, f"Unexpected keys: {unexpected[:5]}"

    # 3. Merge LoRA into clean standard nn.Linear weights
    for _p_name, parent in list(model.named_modules()):
        for c_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, c_name, child.merged_linear())
    model.eval().cpu().float()

    # 4. Export Encoder+CTC and quantize with per_channel=True, keeping 5049-class ctc_lo FP32!
    enc_fp32 = WORK_DIR / "sw2_encoder_ctc.fp32.onnx"
    enc_int8 = WORK_DIR / "sw2_encoder_ctc.int8.onnx"
    dummy_vid = torch.randn(1, 1, 32, 88, 88)
    enc_mod = EncoderCTCExport(model)
    with torch.no_grad():
        ref_enc, ref_ctc = enc_mod(dummy_vid)

    torch.onnx.export(
        enc_mod,
        (dummy_vid,),
        str(enc_fp32),
        input_names=["video"],
        output_names=["enc_feat", "log_probs"],
        dynamic_axes={"video": {2: "time"}, "enc_feat": {1: "time"}, "log_probs": {0: "time"}},
        opset_version=17,
        dynamo=False,
    )
    excl_enc = find_head_nodes(enc_fp32, ("ctc_lo", "frontend3d"))
    print(f"[EXPORT] Encoder excluded nodes: {excl_enc}", flush=True)
    quantize_dynamic(
        str(enc_fp32),
        str(enc_int8),
        weight_type=QuantType.QUInt8,
        per_channel=True,
        nodes_to_exclude=excl_enc,
    )
    sess_enc = ort.InferenceSession(str(enc_int8), providers=["CPUExecutionProvider"])
    q_enc, q_ctc = sess_enc.run(["enc_feat", "log_probs"], {"video": dummy_vid.numpy()})
    print(
        f"[VERIFY ENC] enc_mae={np.abs(q_enc - ref_enc.numpy()).mean():.4f} | "
        f"ctc_mae={np.abs(q_ctc - ref_ctc.numpy()).mean():.4f} | size={enc_int8.stat().st_size/1e6:.2f}MB",
        flush=True,
    )
    enc_fp32.unlink(missing_ok=True)

    # 5. Export Attention Decoder and quantize with per_channel=True, keeping 5049-class output_layer FP32!
    dec_fp32 = WORK_DIR / "sw2_decoder_attn.fp32.onnx"
    dec_int8 = WORK_DIR / "sw2_decoder_attn.int8.onnx"
    dummy_ys = torch.tensor([[model.sos, 42, 100]], dtype=torch.long)
    dummy_mem = torch.randn(1, 32, 768)
    dec_mod = DecoderStepExport(model)
    with torch.no_grad():
        ref_dec = dec_mod(dummy_ys, dummy_mem)

    torch.onnx.export(
        dec_mod,
        (dummy_ys, dummy_mem),
        str(dec_fp32),
        input_names=["ys", "memory"],
        output_names=["log_probs"],
        dynamic_axes={"ys": {0: "batch", 1: "seq"}, "memory": {0: "batch", 1: "time"}, "log_probs": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    excl_dec = find_head_nodes(dec_fp32, ("output_layer",))
    print(f"[EXPORT] Decoder excluded nodes: {excl_dec}", flush=True)
    quantize_dynamic(
        str(dec_fp32),
        str(dec_int8),
        weight_type=QuantType.QUInt8,
        per_channel=True,
        nodes_to_exclude=excl_dec,
    )
    sess_dec = ort.InferenceSession(str(dec_int8), providers=["CPUExecutionProvider"])
    q_dec = sess_dec.run(["log_probs"], {"ys": dummy_ys.numpy(), "memory": dummy_mem.numpy()})[0]
    print(
        f"[VERIFY DEC] dec_mae={np.abs(q_dec - ref_dec.numpy()).mean():.4f} | size={dec_int8.stat().st_size/1e6:.2f}MB",
        flush=True,
    )
    dec_fp32.unlink(missing_ok=True)

    # 6. Upload clean final SW2 INT8 ONNX models to HF Hub
    api = HfApi(token=token)
    for local_p, remote_p in [
        (enc_int8, "hybrid_v2_final/sw2_encoder_ctc.int8.onnx"),
        (dec_int8, "hybrid_v2_final/sw2_decoder_attn.int8.onnx"),
    ]:
        api.upload_file(
            path_or_fileobj=str(local_p),
            path_in_repo=remote_p,
            repo_id=HF_CKPT_REPO,
            repo_type="model",
            commit_message=f"sw2 final clean per-channel ONNX: {remote_p}",
        )
        print(f"[HF] Uploaded {remote_p}", flush=True)


if __name__ == "__main__":
    main()
