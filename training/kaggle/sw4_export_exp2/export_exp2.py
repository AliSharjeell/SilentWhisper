"""Silent Whisper 4 — Fast Export + Selective Quantization Benchmark for Exp 2.

Downloads the already-trained `exp2_unfreeze_shofo250/best_trainable.pt` from HF Hub,
rebuilds the exact Exp 2 model (top 4 Conformer blocks + top 2 decoder layers unfrozen +
LoRA r=24 on lower blocks), merges LoRA, exports FP32 + Selective QUInt8 + Legacy QUInt8
encoders and INT8 decoder, benchmarks full hybrid-beam accuracy & CPU speed on `p3_all`
and `p3_unseen`, and uploads all ONNX artifacts + `onnx_parity.json` to PRIVATE HF Hub.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np

WORK_DIR = Path("/kaggle/working/sw4_export2") if Path("/kaggle/working").exists() else Path("./sw4_export2_work")
TMP_DIR = Path("/tmp/sw4_export2") if Path("/kaggle/working").exists() else WORK_DIR / "tmp"
REPO_DIR = TMP_DIR / "auto_avsr"

HF_V4_CKPT_REPO = "alisharjeell/silent-whisper-v4-checkpoints"
HF_UNSEEN_DATASET = "alisharjeell/silent-whisper-v2-unseen-web"
BASE_MODEL_REPO = "nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base"
TOKENS_URL = "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/tokens.json"
HF_PREFIX = "exp2_unfreeze_shofo250"

CTC_WEIGHT = 0.25
LORA_RANK = 24
UNFREEZE_ENC_FROM = 8
UNFREEZE_DEC_FROM = 4
WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
NEG_INF = -1e20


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
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "safetensors", "huggingface_hub", "onnx", "onnxruntime"]
    )
    if not REPO_DIR.exists():
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/mpc001/auto_avsr.git", str(REPO_DIR)]
        )


def main() -> None:
    bootstrap()
    sys.path.insert(0, str(REPO_DIR))

    import onnx
    import onnxruntime as ort
    import torch
    import torch.nn.functional as F
    from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E
    from huggingface_hub import HfApi, hf_hub_download
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from safetensors.torch import load_file as load_safetensors
    from torch import nn

    token = get_hf_token()
    if token:
        os.environ["HF_TOKEN"] = token

    def normalize_words(text: str) -> list[str]:
        return WORD_RE.findall(text.lower().replace("’", "'"))

    def edit_distance(ref: list[str], hyp: list[str]) -> int:
        prev = list(range(len(hyp) + 1))
        for i, rw in enumerate(ref, 1):
            curr = [i] + [0] * len(hyp)
            for j, hw in enumerate(hyp, 1):
                curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (rw != hw))
            prev = curr
        return prev[-1]

    def decode_tokens(ids: list[int], tokens: list[str]) -> str:
        eos = len(tokens) - 1
        return "".join(tokens[i] for i in ids if 1 < i < eos).replace("▁", " ").strip().lower()

    def greedy_ctc(log_probs: np.ndarray, tokens: list[str]) -> str:
        path = log_probs.argmax(axis=-1)
        eos = len(tokens) - 1
        pieces, last = [], -1
        for tok in path:
            if tok != last and 1 < tok < eos:
                pieces.append(tokens[tok])
            last = tok
        return "".join(pieces).replace("▁", " ").strip().lower()

    def center_crop_88(frames: np.ndarray) -> np.ndarray:
        h, w = frames.shape[1], frames.shape[2]
        if h == 88 and w == 88:
            return frames
        sy, sx = (h - 88) // 2, (w - 88) // 2
        return frames[:, sy : sy + 88, sx : sx + 88]

    def _logsumexp_axis0(arr: np.ndarray) -> np.ndarray:
        m = arr.max(axis=0)
        out = m + np.log(np.sum(np.exp(np.clip(arr - m, -80.0, 0.0)), axis=0))
        return np.where(m <= NEG_INF * 0.5, NEG_INF, out)

    class CTCPrefixScorer:
        def __init__(self, log_probs: np.ndarray, eos: int, blank: int = 0):
            self.x = np.asarray(log_probs, dtype=np.float64)
            self.t_len, self.vocab = self.x.shape
            self.eos = eos
            self.blank = blank
            self.blank_col = self.x[:, blank]

        def initial_state(self):
            r = np.full((self.t_len, 2), NEG_INF, dtype=np.float64)
            r[:, 1] = np.cumsum(self.blank_col)
            return r, 0.0, 0

        def score_candidates(self, state, last_tok: int, cand_ids: np.ndarray):
            r_prev, _psi_prev, pref_len = state
            k_len = len(cand_ids)
            t_len = self.t_len
            r_sum_prev = np.logaddexp(r_prev[:, 0], r_prev[:, 1])
            same_mask = cand_ids == last_tok
            phi = np.full((t_len, k_len), NEG_INF, dtype=np.float64)
            if t_len > 1:
                phi[1:, :] = np.where(same_mask[None, :], r_prev[:-1, 1:2], r_sum_prev[:-1, None])
            if pref_len == 0:
                phi[0, :] = 0.0
            emit = self.x[:, cand_ids]
            r_n = np.full((t_len, k_len), NEG_INF, dtype=np.float64)
            r_b = np.full((t_len, k_len), NEG_INF, dtype=np.float64)
            start_t = pref_len
            if start_t == 0:
                r_n[0] = emit[0]
                for t in range(1, t_len):
                    r_n[t] = np.logaddexp(r_n[t - 1], phi[t]) + emit[t]
                    r_b[t] = np.logaddexp(r_b[t - 1], r_n[t - 1]) + self.blank_col[t]
            elif start_t < t_len:
                for t in range(start_t, t_len):
                    r_n[t] = np.logaddexp(r_n[t - 1], phi[t]) + emit[t]
                    r_b[t] = np.logaddexp(r_b[t - 1], r_n[t - 1]) + self.blank_col[t]
            psi = (
                _logsumexp_axis0(phi[start_t:] + emit[start_t:])
                if start_t < t_len
                else np.full(k_len, NEG_INF)
            )
            eos_mask = cand_ids == self.eos
            if np.any(eos_mask):
                eos_sc = float(np.logaddexp(r_prev[-1, 0], r_prev[-1, 1]))
                psi = np.where(eos_mask, eos_sc, psi)
            return psi, np.stack([r_n.T, r_b.T], axis=-1)

    def decode_hybrid(enc_np: np.ndarray, ctc_np: np.ndarray, dec_sess, tokens: list[str], eos: int) -> str:
        arg = ctc_np.argmax(axis=-1)
        ctc_em = sum(1 for i, tid in enumerate(arg) if tid != 0 and (i == 0 or tid != arg[i - 1]))
        if ctc_em == 0:
            return ""
        t_len = enc_np.shape[1]
        max_steps = min(max(8, min(120, int(t_len * 0.45) + 4)), max(5, int(ctc_em * 2.2) + 3))
        min_steps = int(ctc_em * 0.45) if ctc_em >= 6 else 1
        cap_norm = max(2.0, ctc_em * 1.25)
        scorer = CTCPrefixScorer(ctc_np, eos=eos)
        hyps = [(0.0, 0.0, 0.0, [eos], scorer.initial_state())]
        ended = []
        for step_i in range(max_steps):
            if not hyps:
                break
            ys = np.array([hh[3] for hh in hyps], dtype=np.int64)
            mem = np.repeat(enc_np, len(ys), axis=0)
            lp_np = dec_sess.run(["log_probs"], {"ys": ys, "memory": mem})[0]
            nxt = []
            for b in range(len(hyps)):
                _j, b_att, _b_ctc, sq, c_st = hyps[b]
                row = lp_np[b]
                top_ids = np.argpartition(row, -16)[-16:]
                if eos not in top_ids:
                    top_ids = np.append(top_ids, eos)
                last_tok = sq[-1] if len(sq) > 1 else -1
                psi, next_r = scorer.score_candidates(c_st, last_tok, top_ids)
                for k_i, tok in enumerate(top_ids):
                    tk = int(tok)
                    if tk <= 1:
                        continue
                    att_sc = b_att + float(row[tk])
                    ctc_sc = float(psi[k_i])
                    joint = (1.0 - CTC_WEIGHT) * att_sc + CTC_WEIGHT * ctc_sc
                    if tk == eos:
                        if len(sq) - 1 >= min_steps:
                            ended.append((joint, sq[1:]))
                    else:
                        nxt.append((joint, att_sc, ctc_sc, sq + [tk], (next_r[k_i], ctc_sc, len(sq))))
            nxt.sort(key=lambda z: z[0], reverse=True)
            hyps = nxt[:4]
            if len(ended) >= 4 and step_i >= min_steps and hyps:
                be = max(ended, key=lambda z: z[0] / (min(max(1.0, float(len(z[1]))), cap_norm) ** 0.45))
                if hyps[0][0] / (cap_norm**0.45) < be[0] / (min(max(1.0, float(len(be[1]))), cap_norm) ** 0.45) - 1.5:
                    break
        if not ended:
            ended = [(hh[0], hh[3][1:]) for hh in hyps if len(hh[3]) > 1]
        ended.sort(key=lambda z: z[0] / (min(max(1.0, float(len(z[1]))), cap_norm) ** 0.45), reverse=True)
        return decode_tokens(ended[0][1], tokens) if ended else greedy_ctc(ctc_np, tokens)

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, rank: int = 24, alpha: float = 24.0):
            super().__init__()
            self.base = base
            self.scaling = alpha / rank
            self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
            self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        def merged_linear(self) -> nn.Linear:
            m = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
            with torch.no_grad():
                w = self.base.weight.float() + (self.lora_b.float() @ self.lora_a.float()) * self.scaling
                m.weight.copy_(w.to(self.base.weight.dtype))
                if self.base.bias is not None:
                    m.bias.copy_(self.base.bias)
            return m

    class EncoderCTCExport(nn.Module):
        def __init__(self, e2e: E2E):
            super().__init__()
            self.frontend, self.proj_encoder, self.encoder, self.ctc_lo = (
                e2e.frontend,
                e2e.proj_encoder,
                e2e.encoder,
                e2e.ctc.ctc_lo,
            )

        def forward(self, video: torch.Tensor):
            enc, _ = self.encoder(self.proj_encoder(self.frontend(video.transpose(1, 2))), None)
            return enc, F.log_softmax(self.ctc_lo(enc), dim=-1).squeeze(0)

    class DecoderStepExport(nn.Module):
        def __init__(self, e2e: E2E):
            super().__init__()
            self.decoder = e2e.decoder

        def forward(self, ys: torch.Tensor, memory: torch.Tensor):
            s = ys.size(1)
            idx = torch.arange(s, device=ys.device)
            ym = (idx.unsqueeze(0) <= idx.unsqueeze(1)).unsqueeze(0)
            x = self.decoder.embed(ys)
            for layer in self.decoder.decoders:
                x, _, _, _ = layer(x, ym, memory, None)
            return F.log_softmax(self.decoder.output_layer(self.decoder.after_norm(x[:, -1, :])), dim=-1)

    tokens = json.loads(urlopen(TOKENS_URL, timeout=60).read().decode("utf-8"))
    model = E2E(odim=len(tokens), modality="video", ctc_weight=CTC_WEIGHT)
    raw = load_safetensors(hf_hub_download(BASE_MODEL_REPO, "model.safetensors"))
    mapped = {}
    for k, v in raw.items():
        nk = k.removeprefix("vsr.")
        if nk.startswith("encoder.frontend."):
            nk = "frontend." + nk[len("encoder.frontend.") :]
        elif nk.startswith("encoder.embed.0."):
            nk = "proj_encoder." + nk[len("encoder.embed.0.") :]
        mapped[nk] = v
    model.load_state_dict(mapped, strict=True)

    # Apply the exact same LoRA layout on lower blocks (0..7 enc, 0..3 dec)
    targets = ("linear_q", "linear_k", "linear_v", "linear_out", "w_1", "w_2")
    for mn, mod in list(model.named_modules()):
        is_low_enc = mn.startswith("encoder.encoders.") and mn.split(".")[2].isdigit() and int(mn.split(".")[2]) < UNFREEZE_ENC_FROM
        is_low_dec = mn.startswith("decoder.decoders.") and mn.split(".")[2].isdigit() and int(mn.split(".")[2]) < UNFREEZE_DEC_FROM
        if not (is_low_enc or is_low_dec):
            continue
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, nn.Linear) and cn in targets:
                setattr(mod, cn, LoRALinear(ch, rank=LORA_RANK, alpha=float(LORA_RANK)))

    ckpt_p = Path(hf_hub_download(HF_V4_CKPT_REPO, f"{HF_PREFIX}/best_trainable.pt", repo_type="model", token=token))
    sd = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    # Drop training-only phoneme_head keys cleanly
    sd_clean = {k: v for k, v in sd.items() if not k.startswith("phoneme_head.")}
    missing, unexpected = model.load_state_dict(sd_clean, strict=False)
    print(f"[EXPORT] Loaded best_trainable.pt: loaded={len(sd_clean)} unexpected={len(unexpected)} missing_base_ok={len(missing)}", flush=True)
    assert len(unexpected) == 0, f"Unexpected keys in checkpoint: {unexpected[:10]}"

    # Merge LoRA into standard nn.Linear
    for _mn, parent in list(model.named_modules()):
        for cn, ch in list(parent.named_children()):
            if isinstance(ch, LoRALinear):
                setattr(parent, cn, ch.merged_linear())
    model = model.eval().cpu().float()

    out_dir = WORK_DIR / "onnx_best"
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_fp32 = out_dir / "sw4_encoder_ctc.fp32.onnx"
    enc_sel_u8 = out_dir / "sw4_encoder_ctc.selective_int8.onnx"
    enc_leg_u8 = out_dir / "sw4_encoder_ctc.int8.onnx"
    dec_fp32 = out_dir / "sw4_decoder_attn.fp32.onnx"
    dec_int8 = out_dir / "sw4_decoder_attn.int8.onnx"

    torch.onnx.export(
        EncoderCTCExport(model),
        (torch.randn(1, 1, 32, 88, 88),),
        str(enc_fp32),
        input_names=["video"],
        output_names=["enc_feat", "log_probs"],
        dynamic_axes={"video": {2: "time"}, "enc_feat": {1: "time"}, "log_probs": {0: "time"}},
        opset_version=17,
        dynamo=False,
    )
    torch.onnx.export(
        DecoderStepExport(model),
        (torch.tensor([[model.sos, 42, 100]], dtype=torch.long), torch.randn(1, 32, 768)),
        str(dec_fp32),
        input_names=["ys", "memory"],
        output_names=["log_probs"],
        dynamic_axes={"ys": {0: "batch", 1: "seq"}, "memory": {0: "batch", 1: "time"}, "log_probs": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    def find_nodes(path: Path, kws: tuple[str, ...]) -> list[str]:
        m = onnx.load(str(path))
        return [
            n.name
            for n in m.graph.node
            if n.op_type in ("MatMul", "Gemm", "Conv")
            and any(k in " ".join([n.name, *n.input, *n.output]).lower() for k in kws)
        ]

    # Print sample encoder node names so we verify exact block naming!
    m_enc = onnx.load(str(enc_fp32))
    sample_nodes = [n.name for n in m_enc.graph.node if n.op_type in ("MatMul", "Gemm")][:12]
    print("[EXPORT] Sample MatMul/Gemm nodes:", sample_nodes, flush=True)

    leg_excl = find_nodes(enc_fp32, ("ctc_lo", "frontend3d"))
    sel_excl = find_nodes(
        enc_fp32,
        (
            "ctc_lo", "frontend3d", "conv_module",
            "encoders.8", "encoders.9", "encoders.10", "encoders.11",
            "encoders/8", "encoders/9", "encoders/10", "encoders/11",
            "encoders.8/", "encoders.9/", "encoders.10/", "encoders.11/",
        ),
    )
    print(f"[EXPORT] leg_excl={len(leg_excl)} sel_excl={len(sel_excl)}", flush=True)

    # Quantize ONLY MatMul/Gemm (never Conv!) so 3D/2D ResNet & Conformer conv_module stay pure FP32.
    quantize_dynamic(
        str(enc_fp32),
        str(enc_leg_u8),
        weight_type=QuantType.QUInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_exclude=leg_excl,
    )
    quantize_dynamic(
        str(enc_fp32),
        str(enc_sel_u8),
        weight_type=QuantType.QUInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_exclude=sel_excl,
    )
    quantize_dynamic(
        str(dec_fp32),
        str(dec_int8),
        weight_type=QuantType.QUInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_exclude=find_nodes(dec_fp32, ("output_layer",)),
    )

    # Load p3_all & p3_unseen for exact hybrid-beam parity comparison
    utar = Path(hf_hub_download(HF_UNSEEN_DATASET, "unseen_silent_webcam.tar", repo_type="dataset", token=token))
    train_p = set()
    p3_all = []
    with tarfile.open(utar, "r:") as arch:
        while first := arch.next():
            second, third = arch.next(), arch.next()
            if not (second and third):
                break
            arr = np.load(io.BytesIO(arch.extractfile(first).read()), allow_pickle=False)
            txt = arch.extractfile(second).read().decode("utf-8").strip()
            info = json.loads(arch.extractfile(third).read())
            if info.get("split") == "silent_test":
                p3_all.append((center_crop_88(arr), txt))
            else:
                train_p.add(tuple(normalize_words(txt)))

    dec_sess = ort.InferenceSession(str(dec_int8), providers=["CPUExecutionProvider"])
    parity: dict[str, Any] = {"leg_excl": len(leg_excl), "sel_excl": len(sel_excl)}
    for name, ep in [("fp32_enc", enc_fp32), ("selective_quint8_enc", enc_sel_u8), ("legacy_quint8_enc", enc_leg_u8)]:
        esess = ort.InferenceSession(str(ep), providers=["CPUExecutionProvider"])
        t0 = time.time()
        all_e = all_w = all_ex = uns_e = uns_w = uns_ex = 0
        for crops, ref in p3_all:
            vid = ((crops.astype(np.float32) / 255.0 - 0.421) / 0.165)[None, None]
            enc_np, ctc_np = esess.run(["enc_feat", "log_probs"], {"video": vid})
            hyp = decode_hybrid(enc_np, ctc_np, dec_sess, tokens, model.eos)
            rw = normalize_words(ref)
            ed = edit_distance(rw, normalize_words(hyp))
            all_e += ed
            all_w += len(rw)
            all_ex += int(ed == 0)
            if tuple(rw) not in train_p:
                uns_e += ed
                uns_w += len(rw)
                uns_ex += int(ed == 0)
        parity[name] = {
            "size_mb": round(ep.stat().st_size / 1e6, 2),
            "p3_all_wer": round(100.0 * all_e / max(1, all_w), 2),
            "p3_all_edits": all_e,
            "p3_all_exact": all_ex,
            "p3_unseen_wer": round(100.0 * uns_e / max(1, uns_w), 2),
            "p3_unseen_edits": uns_e,
            "p3_unseen_exact": uns_ex,
            "cpu_sec": round(time.time() - t0, 1),
        }
        print(f"[QUANT PARITY :: {name}] {json.dumps(parity[name])}", flush=True)

    rp = WORK_DIR / "onnx_parity.json"
    rp.write_text(json.dumps(parity, indent=2), encoding="utf-8")

    api = HfApi(token=token)
    for local_f, remote_f in [
        (rp, f"{HF_PREFIX}/onnx_parity.json"),
        (enc_sel_u8, f"{HF_PREFIX}/best/sw4_encoder_ctc.selective_int8.onnx"),
        (enc_leg_u8, f"{HF_PREFIX}/best/sw4_encoder_ctc.int8.onnx"),
        (enc_fp32, f"{HF_PREFIX}/best/sw4_encoder_ctc.fp32.onnx"),
        (dec_int8, f"{HF_PREFIX}/best/sw4_decoder_attn.int8.onnx"),
    ]:
        api.upload_file(
            path_or_fileobj=str(local_f),
            path_in_repo=remote_f,
            repo_id=HF_V4_CKPT_REPO,
            repo_type="model",
            commit_message=f"sw4 exp2 export: {remote_f}",
        )
        print(f"[HF] Uploaded {remote_f} ({local_f.stat().st_size / 1e6:.1f} MB)", flush=True)
    print("[EXPORT] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
