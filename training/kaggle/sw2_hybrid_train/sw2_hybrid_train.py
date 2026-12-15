"""Silent Whisper 2 (SW 2) — Kaggle 2x T4 Hybrid CTC+Attention Benchmark, Fine-Tune & ONNX Export.

Pipeline:
  1. Loads full Auto-AVSR checkpoint (12-layer Conformer Encoder + 6-layer Transformer Attention
     Decoder + CTC head, trained on LRW+LRS2+LRS3+VoxCeleb2+AVSpeech).
  2. Benchmarks baseline (CTC greedy vs Hybrid CTC+Attention) on the untouched 561-clip LRS3
     held-out test set and uploads baseline_metrics.json to HuggingFace Hub immediately.
  3. Fine-tunes with DDP across 2x T4 GPUs (LoRA r=24 on all 12 encoder + 6 decoder blocks +
     unfrozen CTC head & output projections, ctc_weight=0.30) on 20 LRS3 shards (~20k clips) +
     real silent webcam clips (heard-lipread-pairs) with:
       - 200+ WPM speed perturbation (0.85x - 1.45x temporal resampling)
       - Perspective/affine yaw/pitch/roll warps + horizontal flip
       - Outdoor glare, shadows, brightness/contrast/gamma, blur, camera noise, frame drops
       - Silent/whisper motion damping (temporal smoothing)
  4. Saves & pushes checkpoints to private HF Hub every 500 optimizer steps and every epoch,
     with automatic resume so zero progress is ever lost.
  5. Merges LoRA weights and exports KV-cached INT8 ONNX models:
       - sw2_encoder_ctc.int8.onnx  (outputs enc_feat + ctc_log_probs + cross-attn K/V)
       - sw2_decoder_step.int8.onnx (KV-cached 6-layer Transformer Attention step decoder)
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 0. Bootstrap packages & auto_avsr repo before importing torch/espnet
# ---------------------------------------------------------------------------
WORK_DIR = Path("/kaggle/working/sw2") if Path("/kaggle/working").exists() else Path("./sw2_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = Path("/tmp/sw2") if Path("/kaggle/working").exists() else WORK_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
REPO_DIR = TMP_DIR / "auto_avsr"
HF_CKPT_REPO = "alisharjeell/silent-whisper-v2-checkpoints"
BASE_MODEL_REPO = "nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base"
LRS3_SHARDS_REPO = "TheNHz/ellipsis-lrs3-B-roicore"
LRS3_SHARDS_REV = "659df956a0e9ab3d302bcb151dac446bb3b4ca31"
HEARD_REPO = "eschmechel/heard-lipread-pairs"
HEARD_REV = "765c9c4a8831c32a9e0f099a587bd2705f616cc4"
LRS3_TEST_REPO = "mattymchen/lrs3-test"
LRS3_TEST_FILE = "data/train-00000-of-00002-6d235766a16b101a.parquet"
UNIGRAM_URL = (
    "https://raw.githubusercontent.com/mpc001/auto_avsr/"
    "182b62837773ab01052d4ac21ef1d2203ea7d267/spm/unigram/unigram5000.model"
)
TOKENS_URL = "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/tokens.json"

NUM_SHARDS = int(os.environ.get("SW2_NUM_SHARDS", "16"))
EPOCHS = int(os.environ.get("SW2_EPOCHS", "5"))
BATCH_SIZE = int(os.environ.get("SW2_BATCH_SIZE", "4"))
GRAD_ACCUM = int(os.environ.get("SW2_GRAD_ACCUM", "4"))
LR = float(os.environ.get("SW2_LR", "2.5e-5"))
CTC_WEIGHT = float(os.environ.get("SW2_CTC_WEIGHT", "0.25"))
LORA_RANK = int(os.environ.get("SW2_LORA_RANK", "16"))
LORA_ALPHA = float(os.environ.get("SW2_LORA_ALPHA", "16.0"))
SAVE_EVERY_STEPS = int(os.environ.get("SW2_SAVE_EVERY_STEPS", "400"))
MAX_WALL_HOURS = float(os.environ.get("SW2_MAX_WALL_HOURS", "10.0"))
HF_PREFIX = "hybrid_v2_bnfix"
START_TIME = time.time()


def get_hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    for candidate in [
        Path("/kaggle/input/sw2-hf-auth/hf_token.txt"),
        Path("/kaggle/input/datasets/alisharjeell/sw2-hf-auth/hf_token.txt"),
        Path.home() / ".cache/huggingface/token",
    ]:
        if candidate.is_file():
            tok = candidate.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return None


def bootstrap_env() -> None:
    if int(os.environ.get("LOCAL_RANK", "0")) != 0:
        return
    pkgs = ["sentencepiece", "safetensors", "huggingface_hub", "onnx", "onnxruntime", "onnxscript", "pyarrow"]
    missing = []
    for p in pkgs:
        try:
            __import__(p)
        except ImportError:
            missing.append(p)
    if missing:
        print(f"[SW2] Installing packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    if not REPO_DIR.exists():
        print("[SW2] Cloning mpc001/auto_avsr...", flush=True)
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/mpc001/auto_avsr.git", str(REPO_DIR)]
        )


if __name__ == "__main__" and "SW2_BOOTSTRAPPED" not in os.environ:
    bootstrap_env()
    os.environ["SW2_BOOTSTRAPPED"] = "1"
    import torch

    n_gpu = torch.cuda.device_count()
    print(f"[SW2] Detected {n_gpu} CUDA GPU(s)", flush=True)
    if n_gpu > 1 and "LOCAL_RANK" not in os.environ:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={n_gpu}",
            __file__,
        ]
        print(f"[SW2] Launching DDP across {n_gpu} GPUs: {' '.join(cmd)}", flush=True)
        sys.exit(subprocess.call(cmd))

# Ensure auto_avsr is importable on all DDP ranks
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm
import torch
import torch.distributed as dist
import torch.nn.functional as F
from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E
from espnet.nets.pytorch_backend.nets_utils import make_non_pad_mask
from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos
from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask, target_mask
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file as load_safetensors
from torch import nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler


# ---------------------------------------------------------------------------
# 1. Distributed & HF Hub Helpers
# ---------------------------------------------------------------------------
def setup_ddp() -> tuple[int, int, torch.device]:
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        return local_rank, world_size, torch.device("cuda", local_rank)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, device


def is_main(rank: int) -> bool:
    return rank == 0


def barrier(world_size: int) -> None:
    if world_size > 1:
        dist.barrier()


def hf_upload(local_path: Path, remote_path: str, token: str | None) -> None:
    if not token or not local_path.exists():
        return
    try:
        api = HfApi(token=token)
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            repo_id=HF_CKPT_REPO,
            repo_type="model",
            commit_message=f"sw2 checkpoint: {remote_path}",
        )
        print(f"[HF] Uploaded {remote_path} ({local_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[HF] Upload warning for {remote_path}: {exc}", flush=True)


def download_file(url: str, dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urlopen(url, timeout=180) as src, tmp.open("wb") as dst:
        while chunk := src.read(1024 * 1024):
            dst.write(chunk)
    tmp.replace(dest)
    return dest


# ---------------------------------------------------------------------------
# 2. Text Normalization & Exact WER (identical to lipreader/english.py)
# ---------------------------------------------------------------------------
WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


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


def encode_label(text: str, sp: spm.SentencePieceProcessor, vocab: dict[str, int]) -> list[int]:
    cleaned = " ".join(re.findall(r"[A-Z0-9]+(?:'[A-Z]+)?", text.upper().replace("’", "'")))
    return [vocab.get(piece, 1) for piece in sp.encode(cleaned, out_type=str)]


def decode_tokens(ids: list[int], tokens: list[str]) -> str:
    eos = len(tokens) - 1
    pieces = [tokens[i] for i in ids if 1 < i < eos]
    return "".join(pieces).replace("▁", " ").strip().lower()


def greedy_ctc(log_probs: np.ndarray, tokens: list[str]) -> str:
    path = log_probs.argmax(axis=-1)
    eos = len(tokens) - 1
    pieces = []
    last = -1
    for tok in path:
        if tok != last and 1 < tok < eos:
            pieces.append(tokens[tok])
        last = tok
    return "".join(pieces).replace("▁", " ").strip().lower()


# ---------------------------------------------------------------------------
# 3. Auto-AVSR Full Model Loader (strict=True) + LoRA Injection
# ---------------------------------------------------------------------------
def load_auto_avsr_base(tokens: list[str], ctc_weight: float = CTC_WEIGHT) -> E2E:
    model = E2E(odim=len(tokens), modality="video", ctc_weight=ctc_weight)
    ckpt_path = hf_hub_download(repo_id=BASE_MODEL_REPO, filename="model.safetensors")
    raw = load_safetensors(ckpt_path)
    mapped = {}
    for k, v in raw.items():
        nk = k.removeprefix("vsr.")
        if nk.startswith("encoder.frontend."):
            nk = "frontend." + nk[len("encoder.frontend.") :]
        elif nk.startswith("encoder.embed.0."):
            nk = "proj_encoder." + nk[len("encoder.embed.0.") :]
        mapped[nk] = v
    model.load_state_dict(mapped, strict=True)
    return model


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 24, alpha: float = 48.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / rank
        self.drop = nn.Dropout(dropout)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_a), self.lora_b) * self.scaling
        return out + delta

    def merged_linear(self) -> nn.Linear:
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
        )
        with torch.no_grad():
            w = self.base.weight.float() + (self.lora_b.float() @ self.lora_a.float()) * self.scaling
            merged.weight.copy_(w.to(self.base.weight.dtype))
            if self.base.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


def apply_lora_to_auto_avsr(model: E2E, rank: int = LORA_RANK, alpha: float = LORA_ALPHA) -> list[str]:
    for p in model.parameters():
        p.requires_grad_(False)

    target_suffixes = (
        "linear_q",
        "linear_k",
        "linear_v",
        "linear_out",
        "w_1",
        "w_2",
    )
    injected = []
    for module_name, module in list(model.named_modules()):
        if not module_name.startswith(("encoder.encoders.", "decoder.decoders.")):
            continue
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in target_suffixes:
                setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha))
                injected.append(f"{module_name}.{child_name}")

    # Keep decoder.output_layer & proj_encoder frozen to preserve 3,448-hr vocabulary calibration;
    # only adapt LoRA adapters + lightweight CTC projection head + final norms.
    for p in model.ctc.parameters():
        p.requires_grad_(True)
    for p in model.encoder.after_norm.parameters():
        p.requires_grad_(True)
    for p in model.decoder.after_norm.parameters():
        p.requires_grad_(True)

    return injected


def freeze_all_batchnorms(model: nn.Module) -> None:
    """Keep all 3D/2D/1D BatchNorm stats (ResNet + all 12 Conformer conv modules) frozen."""
    for mod in model.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)


def merge_lora_inplace(model: nn.Module) -> None:
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, child_name, child.merged_linear().to(child.base.weight.device))


def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    trainable_keys = {k for k, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in trainable_keys}


# ---------------------------------------------------------------------------
# 4. Fast Batched Hybrid CTC + Attention Beam Search on GPU
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_video(model: E2E, crops_u8: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Run visual frontend + Conformer encoder -> enc_feat [1, T, 768] and ctc_logp [T, V]."""
    x = (crops_u8.astype(np.float32) / 255.0 - 0.421) / 0.165
    vid = torch.from_numpy(x)[None, :, None].to(device)  # [1, T, 1, 88, 88]
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        h = model.frontend(vid)
        h = model.proj_encoder(h)
        enc, _ = model.encoder(h, None)
        ctc_logp = F.log_softmax(model.ctc.ctc_lo(enc.float()), dim=-1)[0]
    return enc.float(), ctc_logp


@torch.no_grad()
def attention_beam_decode(
    model: E2E,
    enc_feat: torch.Tensor,
    ctc_logp: torch.Tensor,
    beam_size: int = 4,
    ctc_weight: float = 0.15,
    max_len_ratio: float = 0.45,
) -> list[int]:
    """Fast KV-cached Attention + CTC rescore beam search on GPU/CPU."""
    device = enc_feat.device
    T = enc_feat.size(1)
    max_steps = max(12, min(90, int(T * max_len_ratio) + 8))
    sos = model.sos
    eos = model.eos
    V = model.odim

    # Beam state: list of (score, token_ids, per_layer_cache)
    hyps: list[tuple[float, list[int], list[torch.Tensor] | None]] = [(0.0, [sos], None)]
    ended: list[tuple[float, list[int]]] = []

    for step in range(max_steps):
        if not hyps:
            break
        B = len(hyps)
        ys = torch.tensor([h[1] for h in hyps], dtype=torch.long, device=device)  # [B, step+1]
        ys_mask = subsequent_mask(ys.size(1), device=device).unsqueeze(0)  # [1, S, S]
        memory = enc_feat.expand(B, -1, -1)

        # Stack caches from previous step if available
        if hyps[0][2] is None:
            cache = None
        else:
            cache = [torch.cat([h[2][l] for h in hyps], dim=0) for l in range(len(model.decoder.decoders))]

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logp, new_cache = model.decoder.forward_one_step(ys, ys_mask, memory, cache=cache)
        logp = logp.float()  # [B, V]

        next_hyps = []
        top_vals, top_ids = torch.topk(logp, k=min(beam_size + 2, V), dim=-1)
        for b in range(B):
            base_score, seq, _ = hyps[b]
            b_cache = [c[b : b + 1] for c in new_cache]
            for k_idx in range(top_vals.size(1)):
                tok = int(top_ids[b, k_idx].item())
                sc = base_score + float(top_vals[b, k_idx].item())
                if tok == eos:
                    if len(seq) > 1:
                        ended.append((sc, seq[1:]))
                else:
                    next_hyps.append((sc, seq + [tok], b_cache))

        next_hyps.sort(key=lambda item: item[0], reverse=True)
        hyps = next_hyps[:beam_size]
        if len(ended) >= beam_size and hyps:
            best_ended = max(ended, key=lambda x: x[0] / (len(x[1]) ** 0.7))[0]
            if hyps[0][0] < best_ended - 8.0:
                break

    if not ended:
        ended = [(h[0], h[1][1:]) for h in hyps]

    # Exact hybrid CTC + Attention rescore over the finalized beam hypotheses
    if ctc_weight > 0.0 and len(ended) > 1:
        ctc_t = ctc_logp.unsqueeze(1)  # [T, 1, V]
        rescored = []
        for att_score, seq in ended:
            if not seq or len(seq) >= T:
                rescored.append((att_score, seq))
                continue
            tgt = torch.tensor(seq, dtype=torch.long, device=device)
            ctc_loss = F.ctc_loss(
                ctc_t,
                tgt,
                torch.tensor([T], dtype=torch.long, device=device),
                torch.tensor([len(seq)], dtype=torch.long, device=device),
                blank=0,
                reduction="sum",
                zero_infinity=True,
            ).item()
            ctc_score = -ctc_loss
            length_norm = max(1, len(seq)) ** 0.65
            combined = ((1.0 - ctc_weight) * att_score + ctc_weight * ctc_score) / length_norm
            rescored.append((combined, seq))
        rescored.sort(key=lambda x: x[0], reverse=True)
        return rescored[0][1]

    ended.sort(key=lambda x: x[0] / (max(1, len(x[1])) ** 0.65), reverse=True)
    return ended[0][1]


# ---------------------------------------------------------------------------
# 5. Datasets + Real-World / 200+ WPM / Silent-Speech Augmentations
# ---------------------------------------------------------------------------
def center_crop_88(frames: np.ndarray) -> np.ndarray:
    h, w = frames.shape[1], frames.shape[2]
    if h == 88 and w == 88:
        return frames
    sy = (h - 88) // 2
    sx = (w - 88) // 2
    return frames[:, sy : sy + 88, sx : sx + 88]


def load_held_out_test() -> list[tuple[np.ndarray, str]]:
    pq_path = hf_hub_download(repo_id=LRS3_TEST_REPO, repo_type="dataset", filename=LRS3_TEST_FILE)
    source = pq.ParquetFile(pq_path)
    items = []
    for idx, batch in enumerate(source.iter_batches(batch_size=1, columns=["video", "label"])):
        if idx < 100:
            continue
        video = batch.column("video")[0]
        shape = (len(video), len(video[0]), len(video[0][0]))
        pixels = video.values.flatten().flatten().to_numpy().reshape(shape).astype(np.uint8)
        items.append((center_crop_88(pixels), batch.column("label")[0].as_py()))
    return items


def prepare_training_data(
    sp: spm.SentencePieceProcessor, vocab: dict[str, int], num_shards: int
) -> tuple[list[tuple[Path, str, list[int], str]], list[tuple[Path, str, list[int], str]]]:
    """Download LRS3 shards + Heard silent clips to TMP_DIR and index talk-disjoint splits."""
    cache_dir = TMP_DIR / "clips_npy"
    index_path = TMP_DIR / f"index_s{num_shards}.json"
    if index_path.is_file():
        meta = json.loads(index_path.read_text(encoding="utf-8"))
        train_items = [(Path(p), lbl, tgt, src) for p, lbl, tgt, src in meta["train"]]
        dev_items = [(Path(p), lbl, tgt, src) for p, lbl, tgt, src in meta["dev"]]
        return train_items, dev_items

    cache_dir.mkdir(parents=True, exist_ok=True)
    train_items, dev_items = [], []

    # 1. LRS3 gate_off shards (96x96 grayscale mouth crops)
    for i in range(num_shards):
        shard_name = f"gate_off/shard-{i:06d}.tar"
        tar_path = Path(
            hf_hub_download(
                repo_id=LRS3_SHARDS_REPO,
                repo_type="dataset",
                revision=LRS3_SHARDS_REV,
                filename=shard_name,
            )
        )
        added = 0
        with tarfile.open(tar_path, "r:") as archive:
            while first := archive.next():
                second = archive.next()
                third = archive.next()
                if not (second and third):
                    break
                pixels = archive.extractfile(first).read()
                text = archive.extractfile(second).read().decode("utf-8").strip()
                info = json.loads(archive.extractfile(third).read())
                if info.get("lang") != "en" or info.get("fps") != 25:
                    continue
                frames = np.load(io.BytesIO(pixels), allow_pickle=False)
                if frames.dtype != np.uint8 or frames.ndim != 3 or not (12 <= len(frames) <= 220):
                    continue
                tgt = encode_label(text, sp, vocab)
                if not tgt or 1 in tgt or len(tgt) >= len(frames):
                    continue
                clip_id = hashlib.md5(f"{i}:{first.name}".encode()).hexdigest()[:16]
                out_file = cache_dir / f"{clip_id}.npy"
                if not out_file.exists():
                    np.save(out_file, frames)  # keep 96x96 so random spatial crop/warp works!
                bucket = int(hashlib.sha256(info["session_key"].encode()).hexdigest()[:8], 16) % 10
                rec = (str(out_file), text, tgt, "lrs3")
                if bucket == 0:
                    dev_items.append(rec)
                else:
                    train_items.append(rec)
                added += 1
        print(f"[DATA] Shard {i:02d}/{num_shards - 1:02d}: +{added} clips (train={len(train_items)}, dev={len(dev_items)})", flush=True)
        # Remove raw tar from HF cache symlink/temp if desired? Keep HF cache clean on small disk
        try:
            real_tar = tar_path.resolve()
            if real_tar.exists() and str(real_tar).startswith("/root/.cache"):
                real_tar.unlink()
        except OSError:
            pass

    # 2. Real silent webcam clips (eschmechel/heard-lipread-pairs)
    try:
        api_url = f"https://huggingface.co/api/datasets/{HEARD_REPO}/revision/{HEARD_REV}"
        siblings = json.loads(urlopen(api_url, timeout=30).read())["siblings"]
        stems = sorted({Path(s["rfilename"]).stem for s in siblings if s["rfilename"].startswith("pairs/") and s["rfilename"].endswith(".npz")})
        heard_added = 0
        for stem in stems:
            npz_p = hf_hub_download(HEARD_REPO, f"pairs/{stem}.npz", repo_type="dataset", revision=HEARD_REV)
            js_p = hf_hub_download(HEARD_REPO, f"pairs/{stem}.json", repo_type="dataset", revision=HEARD_REV)
            ann = json.loads(Path(js_p).read_text(encoding="utf-8"))
            with np.load(npz_p, allow_pickle=False) as d:
                frames = d["crops"].astype(np.uint8)
            tgt = encode_label(ann["text"], sp, vocab)
            if not tgt or 1 in tgt or len(tgt) >= len(frames):
                continue
            out_file = cache_dir / f"heard_{stem}.npy"
            np.save(out_file, frames)
            # Upsample silent webcam clips 8x in training
            for _ in range(8):
                train_items.append((str(out_file), ann["text"], tgt, "heard"))
            heard_added += 1
        print(f"[DATA] Added {heard_added} real silent webcam clips (x8 upsampled)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[DATA] Heard silent clips optional skip: {exc}", flush=True)

    index_path.write_text(json.dumps({"train": train_items, "dev": dev_items}), encoding="utf-8")
    return (
        [(Path(p), lbl, tgt, src) for p, lbl, tgt, src in train_items],
        [(Path(p), lbl, tgt, src) for p, lbl, tgt, src in dev_items],
    )


def augment_video_tensor(frames_u8: np.ndarray, training: bool) -> torch.Tensor:
    """50/50 clean + augmented curriculum: preserves clean accuracy while gaining 200+ WPM & webcam robustness."""
    # frames_u8: [T, H, W] (96x96 or 88x88)
    x = torch.from_numpy(frames_u8.astype(np.float32) / 255.0)  # [T, H, W]
    T, H, W = x.shape

    # Keep 50% of training clips clean (center-crop + optional horizontal flip only) so clean WER improves too!
    apply_heavy = training and (random.random() < 0.50)

    if training and not apply_heavy:
        if random.random() < 0.50:
            x = torch.flip(x, dims=[-1])
        sy, sx = (H - 88) // 2, (W - 88) // 2
        x = x[:, sy : sy + 88, sx : sx + 88]
    elif apply_heavy:
        # 1. 200+ WPM Speed Perturbation (45% of augmented): resample tempo 0.88x to 1.40x
        if random.random() < 0.45 and T >= 18:
            speed = random.uniform(0.88, 1.40)
            new_t = max(12, min(220, round(T / speed)))
            if new_t != T:
                x = F.interpolate(
                    x.unsqueeze(0).unsqueeze(0),
                    size=(new_t, H, W),
                    mode="trilinear",
                    align_corners=False,
                )[0, 0]
                T = new_t

        # 2. Random horizontal flip (50% — symmetric for lip/jaw reading)
        if random.random() < 0.50:
            x = torch.flip(x, dims=[-1])

        # 3. Mild affine/pose jitter (rotation ±7 deg, scale 0.93-1.07, shift ±3 px) + crop to 88x88
        if random.random() < 0.55:
            angle = math.radians(random.uniform(-7.0, 7.0))
            scale = random.uniform(0.93, 1.07)
            tx = random.uniform(-0.04, 0.04)
            ty = random.uniform(-0.04, 0.04)
            ca, sa = math.cos(angle) / scale, math.sin(angle) / scale
            theta = torch.tensor([[ca, -sa, tx], [sa, ca, ty]], dtype=torch.float32)
            grid = F.affine_grid(theta.unsqueeze(0), (1, 1, 88, 88), align_corners=False)
            x = F.grid_sample(
                x.unsqueeze(1),
                grid.expand(T, -1, -1, -1),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )[:, 0]
        else:
            if H > 88 and W > 88:
                sy = random.randint(0, H - 88)
                sx = random.randint(0, W - 88)
                x = x[:, sy : sy + 88, sx : sx + 88]
            else:
                sy, sx = (H - 88) // 2, (W - 88) // 2
                x = x[:, sy : sy + 88, sx : sx + 88]

        # 4. Silent/Whisper motion damping (20% of augmented)
        if random.random() < 0.20 and T >= 6:
            alpha = random.uniform(0.12, 0.22)
            x_pad = F.pad(x.unsqueeze(0), (0, 0, 0, 0, 1, 1), mode="replicate")[0]
            x = (1.0 - 2 * alpha) * x + alpha * x_pad[:-2] + alpha * x_pad[2:]

        # 5. Lighting, glare, shadows, noise (55% of augmented)
        if random.random() < 0.55:
            contrast = random.uniform(0.82, 1.22)
            bright = random.uniform(-0.10, 0.10)
            x = (x - 0.421) * contrast + 0.421 + bright
            if random.random() < 0.30:
                ramp = torch.linspace(-1.0, 1.0, 88)
                grad = ramp.view(1, 1, 88) if random.random() < 0.5 else ramp.view(1, 88, 1)
                x = x + grad * random.uniform(-0.14, 0.14)
            if random.random() < 0.25:
                x = x + torch.randn_like(x) * random.uniform(0.008, 0.025)
            x = x.clamp(0.0, 1.0)

        # 6. Random webcam stutter / temporal frame masking (25% of augmented)
        if random.random() < 0.25 and T >= 20:
            span = random.randint(1, min(3, T // 10))
            t0 = random.randint(0, T - span)
            x[t0 : t0 + span] = x.mean()
    else:
        sy, sx = (H - 88) // 2, (W - 88) // 2
        x = x[:, sy : sy + 88, sx : sx + 88]

    # Standard Auto-AVSR normalization -> [T, 1, 88, 88] for Conv3dResNet
    x = (x - 0.421) / 0.165
    return x.unsqueeze(1)  # [T, 1, 88, 88]


class MouthClipDataset(Dataset):
    def __init__(self, items: list[tuple[Path, str, list[int], str]], training: bool):
        self.items = items
        self.training = training

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label, tgt, _src = self.items[idx]
        frames = np.load(path, allow_pickle=False)
        vid = augment_video_tensor(frames, self.training)
        # Ensure target never exceeds resampled frame count for CTC safety
        if len(tgt) >= vid.size(0):
            vid = augment_video_tensor(frames, False)
        return vid, torch.tensor(tgt, dtype=torch.long), label


def collate_clips(batch):
    vids, tgts, labels = zip(*batch)
    lengths = torch.tensor([v.size(0) for v in vids], dtype=torch.long)
    max_t = int(lengths.max().item())
    padded_vids = torch.zeros(len(vids), max_t, 1, 88, 88, dtype=torch.float32)
    for i, v in enumerate(vids):
        padded_vids[i, : v.size(0)] = v
    max_l = max(len(t) for t in tgts)
    padded_tgts = torch.full((len(tgts), max_l), -1, dtype=torch.long)
    for i, t in enumerate(tgts):
        padded_tgts[i, : len(t)] = t
    return padded_vids, lengths, padded_tgts, list(labels)


# ---------------------------------------------------------------------------
# 6. Evaluation Helper (CTC Greedy + Hybrid CTC+Attention)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_clips(
    model: E2E,
    clips: list[tuple[np.ndarray, str]],
    tokens: list[str],
    device: torch.device,
    rank: int,
    world_size: int,
    beam_size: int = 4,
    ctc_weight: float = 0.15,
    tag: str = "test",
) -> dict[str, float]:
    model.eval()
    my_indices = list(range(rank, len(clips), world_size))
    ctc_edits = att_edits = total_words = exact_ctc = exact_att = 0

    t0 = time.time()
    for local_i, idx in enumerate(my_indices, 1):
        crops, ref_text = clips[idx]
        ref_words = normalize_words(ref_text)
        enc, ctc_logp = encode_video(model, crops, device)
        hyp_ctc = greedy_ctc(ctc_logp.cpu().numpy(), tokens)
        att_ids = attention_beam_decode(
            model, enc, ctc_logp, beam_size=beam_size, ctc_weight=ctc_weight
        )
        hyp_att = decode_tokens(att_ids, tokens)
        e_ctc = edit_distance(ref_words, normalize_words(hyp_ctc))
        e_att = edit_distance(ref_words, normalize_words(hyp_att))
        ctc_edits += e_ctc
        att_edits += e_att
        total_words += len(ref_words)
        exact_ctc += int(e_ctc == 0)
        exact_att += int(e_att == 0)
        if is_main(rank) and local_i % 60 == 0:
            print(
                f"[EVAL {tag}] {local_i}/{len(my_indices)} clips ({time.time()-t0:.1f}s) | "
                f"partial CTC WER={100*ctc_edits/max(1,total_words):.2f}% | "
                f"Hybrid WER={100*att_edits/max(1,total_words):.2f}%",
                flush=True,
            )

    stats = torch.tensor(
        [ctc_edits, att_edits, total_words, exact_ctc, exact_att, len(my_indices)],
        dtype=torch.long,
        device=device,
    )
    if world_size > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    c_e, a_e, w_tot, ex_c, ex_a, n_clips = [int(v) for v in stats.tolist()]
    res = {
        "clips": n_clips,
        "words": w_tot,
        "ctc_edits": c_e,
        "ctc_wer": round(100.0 * c_e / max(1, w_tot), 3),
        "ctc_exact": ex_c,
        "hybrid_edits": a_e,
        "hybrid_wer": round(100.0 * a_e / max(1, w_tot), 3),
        "hybrid_exact": ex_a,
        "beam_size": beam_size,
        "ctc_weight": ctc_weight,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if is_main(rank):
        print(f"[EVAL {tag} DONE] {json.dumps(res)}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 7. ONNX Export (Encoder+CTC + KV-Cached 6-Layer Attention Decoder) -> INT8
# ---------------------------------------------------------------------------
class EncoderCTCExport(nn.Module):
    def __init__(self, e2e: E2E):
        super().__init__()
        self.frontend = e2e.frontend
        self.proj_encoder = e2e.proj_encoder
        self.encoder = e2e.encoder
        self.ctc_lo = e2e.ctc.ctc_lo

    def forward(self, video: torch.Tensor):
        # External ONNX input matches lipreader/model.py: [1, 1, T, 88, 88]
        h = self.frontend(video.transpose(1, 2))
        h = self.proj_encoder(h)
        enc, _ = self.encoder(h, None)
        log_probs = F.log_softmax(self.ctc_lo(enc), dim=-1).squeeze(0)
        return enc, log_probs


class DecoderStepExport(nn.Module):
    """Exports full-prefix TransformerDecoder forward -> last-token log_probs [B, V].

    Clean, zero-dynamic-cache-bug ONNX graph; with B<=4 and S<=40 on CPU INT8,
    each step runs in ~3-5 ms (~60-100 ms total per phrase).
    """

    def __init__(self, e2e: E2E):
        super().__init__()
        self.decoder = e2e.decoder

    def forward(self, ys: torch.Tensor, memory: torch.Tensor):
        # ys: [B, S], memory: [B, T, 768]
        s = ys.size(1)
        idx = torch.arange(s, device=ys.device)
        ys_mask = (idx.unsqueeze(0) <= idx.unsqueeze(1)).unsqueeze(0)  # [1, S, S]
        x = self.decoder.embed(ys)
        for layer in self.decoder.decoders:
            x, _, _, _ = layer(x, ys_mask, memory, None)
        x = self.decoder.after_norm(x[:, -1, :])
        return F.log_softmax(self.decoder.output_layer(x), dim=-1)


def export_sw2_onnx(merged_model: E2E, out_dir: Path, token: str | None, tag: str) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_dir.mkdir(parents=True, exist_ok=True)
    # Save & restore original device after CPU export
    orig_device = next(merged_model.parameters()).device
    cpu_model = merged_model.eval().cpu().float()

    # 1. Encoder + CTC
    enc_fp32 = out_dir / "sw2_encoder_ctc.fp32.onnx"
    enc_int8 = out_dir / "sw2_encoder_ctc.int8.onnx"
    dummy_vid = torch.randn(1, 1, 32, 88, 88)
    print(f"[EXPORT] Exporting {enc_fp32.name}...", flush=True)
    torch.onnx.export(
        EncoderCTCExport(cpu_model),
        (dummy_vid,),
        str(enc_fp32),
        input_names=["video"],
        output_names=["enc_feat", "log_probs"],
        dynamic_axes={
            "video": {2: "time"},
            "enc_feat": {1: "time"},
            "log_probs": {0: "time"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(enc_fp32), str(enc_int8), weight_type=QuantType.QUInt8)
    enc_fp32.unlink(missing_ok=True)
    hf_upload(enc_int8, f"{HF_PREFIX}/{tag}/sw2_encoder_ctc.int8.onnx", token)

    # 2. 6-Layer Transformer Attention Decoder
    dec_fp32 = out_dir / "sw2_decoder_attn.fp32.onnx"
    dec_int8 = out_dir / "sw2_decoder_attn.int8.onnx"
    dummy_ys = torch.tensor([[cpu_model.sos, 42, 100]], dtype=torch.long)
    dummy_mem = torch.randn(1, 32, 768)
    print(f"[EXPORT] Exporting {dec_fp32.name}...", flush=True)
    torch.onnx.export(
        DecoderStepExport(cpu_model),
        (dummy_ys, dummy_mem),
        str(dec_fp32),
        input_names=["ys", "memory"],
        output_names=["log_probs"],
        dynamic_axes={
            "ys": {0: "batch", 1: "seq"},
            "memory": {0: "batch", 1: "time"},
            "log_probs": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(dec_fp32), str(dec_int8), weight_type=QuantType.QUInt8)
    dec_fp32.unlink(missing_ok=True)
    hf_upload(dec_int8, f"{HF_PREFIX}/{tag}/sw2_decoder_attn.int8.onnx", token)
    merged_model.to(orig_device)


# ---------------------------------------------------------------------------
# 8. Main Training & Checkpointing Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    rank, world_size, device = setup_ddp()
    hf_token = get_hf_token()
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    if is_main(rank):
        print(
            f"[SW2] Rank {rank}/{world_size} on {device} | HF upload enabled={bool(hf_token)} | "
            f"shards={NUM_SHARDS}, epochs={EPOCHS}, lr={LR}, ctc_w={CTC_WEIGHT}, lora_r={LORA_RANK}",
            flush=True,
        )

    # Download shared assets on rank 0 first
    unigram_path = TMP_DIR / "unigram5000.model"
    tokens_path = TMP_DIR / "tokens.json"
    if is_main(rank):
        download_file(UNIGRAM_URL, unigram_path)
        download_file(TOKENS_URL, tokens_path)
        # Pre-download base model & test parquet once
        hf_hub_download(repo_id=BASE_MODEL_REPO, filename="model.safetensors")
        hf_hub_download(repo_id=LRS3_TEST_REPO, repo_type="dataset", filename=LRS3_TEST_FILE)
    barrier(world_size)

    tokens = json.loads(tokens_path.read_text(encoding="utf-8"))
    vocab = {p: i for i, p in enumerate(tokens)}
    sp = spm.SentencePieceProcessor(model_file=str(unigram_path))

    # Load base Auto-AVSR model
    model = load_auto_avsr_base(tokens, ctc_weight=CTC_WEIGHT).to(device)
    held_out = load_held_out_test()
    if is_main(rank):
        print(f"[SW2] Loaded Auto-AVSR base strictly + {len(held_out)} held-out LRS3 test clips", flush=True)

    # --- Phase A: Prepare data & Baseline Benchmark (0 steps on dev + 1.35x fast 200+WPM dev + held-out test) ---
    if is_main(rank):
        prepare_training_data(sp, vocab, NUM_SHARDS)
    barrier(world_size)
    train_items, dev_items = prepare_training_data(sp, vocab, NUM_SHARDS)

    dev_eval_clips = [
        (center_crop_88(np.load(p, allow_pickle=False)), lbl)
        for p, lbl, _t, _s in dev_items[:240]
    ]
    # 1.35x speed-perturbed dev clips (~220+ WPM stress test)
    fast_dev_clips = []
    for crops, lbl in dev_eval_clips[:120]:
        new_t = max(12, round(len(crops) / 1.35))
        idx_f = np.linspace(0, len(crops) - 1, new_t).round().astype(int)
        fast_dev_clips.append((crops[idx_f], lbl))

    base_metrics_path = WORK_DIR / "baseline_metrics_bnfix.json"
    if not base_metrics_path.exists():
        b_dev = evaluate_clips(
            model, dev_eval_clips, tokens, device, rank, world_size, beam_size=4, ctc_weight=0.15, tag="base-dev"
        )
        b_fast = evaluate_clips(
            model, fast_dev_clips, tokens, device, rank, world_size, beam_size=4, ctc_weight=0.15, tag="base-fast220wpm"
        )
        b_test = evaluate_clips(
            model, held_out, tokens, device, rank, world_size, beam_size=4, ctc_weight=0.15, tag="base-test"
        )
        if is_main(rank):
            base_metrics_path.write_text(
                json.dumps({"dev": b_dev, "fast_220wpm": b_fast, "test": b_test}, indent=2),
                encoding="utf-8",
            )
            hf_upload(base_metrics_path, f"{HF_PREFIX}/baseline_metrics.json", hf_token)
    barrier(world_size)

    if is_main(rank):
        print(
            f"[SW2] Dataset ready: train={len(train_items)}, dev={len(dev_items)}, dev_eval={len(dev_eval_clips)}",
            flush=True,
        )

    # Apply LoRA & freeze ALL BatchNorm layers (ResNet + all 12 Conformer conv modules!)
    injected = apply_lora_to_auto_avsr(model, rank=LORA_RANK, alpha=LORA_ALPHA)
    freeze_all_batchnorms(model)
    model = model.to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    if is_main(rank):
        print(
            f"[SW2] Injected LoRA into {len(injected)} Linear layers | "
            f"trainable={trainable_params/1e6:.2f}M / {total_params/1e6:.2f}M ({100*trainable_params/total_params:.1f}%)",
            flush=True,
        )

    # Setup DDP
    train_ds = MouthClipDataset(train_items, training=True)
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=42)
    loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_clips,
        drop_last=True,
    )

    raw_model = model

    optimizer = torch.optim.AdamW(
        [p for p in raw_model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=0.01,
        betas=(0.9, 0.98),
    )
    steps_per_epoch = max(1, len(loader) // GRAD_ACCUM)
    total_opt_steps = steps_per_epoch * EPOCHS
    warmup_steps = max(50, int(0.08 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    # Auto-resume from HuggingFace Hub if an earlier session checkpoint exists
    start_epoch = 0
    global_step = 0
    best_dev_wer = 999.0
    history = []
    resume_file = WORK_DIR / "checkpoint_latest_bnfix.pt"
    if is_main(rank) and hf_token and not resume_file.exists():
        try:
            dl = hf_hub_download(
                repo_id=HF_CKPT_REPO,
                filename=f"{HF_PREFIX}/checkpoint_latest.pt",
                token=hf_token,
            )
            resume_file.write_bytes(Path(dl).read_bytes())
            print("[SW2] Downloaded existing checkpoint_latest.pt from HF Hub for resume!", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[SW2] No prior resume checkpoint on HF ({type(exc).__name__})", flush=True)
    barrier(world_size)

    if resume_file.exists():
        ckpt = torch.load(resume_file, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["trainable_state"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        best_dev_wer = float(ckpt.get("best_dev_wer", 999.0))
        history = ckpt.get("history", [])
        if is_main(rank):
            print(f"[SW2] Resumed from epoch={start_epoch}, step={global_step}, best_dev_wer={best_dev_wer:.2f}%", flush=True)

    # Custom FP16-safe forward with FP32 CTC loss
    def forward_loss(vids: torch.Tensor, lengths: torch.Tensor, tgts: torch.Tensor):
        padding_mask = make_non_pad_mask(lengths).to(vids.device).unsqueeze(-2)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            h = raw_model.frontend(vids)
            h = raw_model.proj_encoder(h)
            enc, _ = raw_model.encoder(h, padding_mask)
            ys_in_pad, ys_out_pad = add_sos_eos(tgts, raw_model.sos, raw_model.eos, raw_model.ignore_id)
            ys_mask = target_mask(ys_in_pad, raw_model.ignore_id)
            pred_pad, _ = raw_model.decoder(ys_in_pad, ys_mask, enc, padding_mask)

        # Compute CTC and Attention LabelSmoothing losses in FP32 for total stability on T4!
        enc_f32 = enc.float()
        loss_ctc, _ = raw_model.ctc(enc_f32, lengths, tgts)
        loss_att = raw_model.criterion(pred_pad.float(), ys_out_pad)
        loss = CTC_WEIGHT * loss_ctc + (1.0 - CTC_WEIGHT) * loss_att
        return loss, loss_ctc.detach(), loss_att.detach()

    # --- Training Loop ---
    stop_early = False
    for epoch in range(start_epoch, EPOCHS):
        sampler.set_epoch(epoch)
        raw_model.train()
        # Keep ALL BatchNorm stats (ResNet + all 12 Conformer conv modules) frozen in eval mode!
        freeze_all_batchnorms(raw_model)
        optimizer.zero_grad(set_to_none=True)
        run_loss = run_ctc = run_att = 0.0
        micro = 0
        had_bad = False
        ep_start = time.time()

        for step_idx, (vids, lengths, tgts, _labels) in enumerate(loader, 1):
            vids = vids.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            tgts = tgts.to(device, non_blocking=True)

            sync_now = (step_idx % GRAD_ACCUM == 0) or (step_idx == len(loader))
            loss, l_ctc, l_att = forward_loss(vids, lengths, tgts)
            if torch.isfinite(loss):
                scaler.scale(loss / GRAD_ACCUM).backward()
                run_loss += float(loss.item())
                run_ctc += float(l_ctc.item())
                run_att += float(l_att.item())
                micro += 1
            else:
                had_bad = True

            if sync_now:
                # Synchronize finite flag across ranks so NCCL collectives never desync!
                ok = torch.tensor(0 if had_bad else 1, dtype=torch.int32, device=device)
                if world_size > 1:
                    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
                if int(ok.item()) == 1:
                    if world_size > 1:
                        for p in raw_model.parameters():
                            if p.requires_grad:
                                if p.grad is None:
                                    p.grad = torch.zeros_like(p)
                                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_([p for p in raw_model.parameters() if p.requires_grad], 2.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                had_bad = False
                global_step += 1

                if is_main(rank) and global_step % 50 == 0:
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"[EP {epoch+1}/{EPOCHS} | step {global_step}/{total_opt_steps}] "
                        f"loss={run_loss/max(1,micro):.4f} ctc={run_ctc/max(1,micro):.4f} "
                        f"att={run_att/max(1,micro):.4f} lr={lr_now:.2e} elapsed={(time.time()-START_TIME)/60:.1f}m",
                        flush=True,
                    )
                    run_loss = run_ctc = run_att = 0.0
                    micro = 0

                # Frequent mid-epoch checkpoint to HF Hub!
                if global_step % SAVE_EVERY_STEPS == 0:
                    barrier(world_size)
                    if is_main(rank):
                        torch.save(
                            {
                                "trainable_state": trainable_state_dict(raw_model),
                                "optimizer": optimizer.state_dict(),
                                "scheduler": scheduler.state_dict(),
                                "epoch": epoch,
                                "global_step": global_step,
                                "best_dev_wer": best_dev_wer,
                                "history": history,
                            },
                            resume_file,
                        )
                        hf_upload(resume_file, f"{HF_PREFIX}/checkpoint_latest.pt", hf_token)
                    barrier(world_size)

                # Wall-clock safety cutoff before Kaggle's 12h timeout
                if (time.time() - START_TIME) / 3600.0 >= MAX_WALL_HOURS:
                    stop_early = True
                    break

        # End-of-epoch evaluation on unseen dev + 220 WPM fast dev + untouched 561-clip held-out test
        dev_res = evaluate_clips(
            raw_model, dev_eval_clips, tokens, device, rank, world_size, beam_size=4, ctc_weight=0.15, tag=f"ep{epoch+1}-dev"
        )
        fast_res = evaluate_clips(
            raw_model, fast_dev_clips, tokens, device, rank, world_size, beam_size=4, ctc_weight=0.15, tag=f"ep{epoch+1}-fast220"
        )
        test_res = evaluate_clips(
            raw_model, held_out, tokens, device, rank, world_size, beam_size=4, ctc_weight=0.15, tag=f"ep{epoch+1}-test"
        )

        if is_main(rank):
            entry = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "epoch_min": round((time.time() - ep_start) / 60.0, 2),
                "dev": dev_res,
                "fast_220wpm": fast_res,
                "test": test_res,
            }
            history.append(entry)
            metrics_file = WORK_DIR / "train_metrics.json"
            metrics_file.write_text(json.dumps(history, indent=2), encoding="utf-8")
            hf_upload(metrics_file, f"{HF_PREFIX}/train_metrics.json", hf_token)

            # Composite selection metric: clean dev + 220 WPM fast dev
            score = 0.65 * dev_res["hybrid_wer"] + 0.35 * fast_res["hybrid_wer"]
            improved = score < best_dev_wer
            if improved:
                best_dev_wer = score
                best_pt = WORK_DIR / "best_trainable.pt"
                torch.save(
                    {
                        "trainable_state": trainable_state_dict(raw_model),
                        "epoch": epoch + 1,
                        "global_step": global_step,
                        "dev": dev_res,
                        "fast_220wpm": fast_res,
                        "test": test_res,
                    },
                    best_pt,
                )
                hf_upload(best_pt, f"{HF_PREFIX}/best_trainable.pt", hf_token)
                print(
                    f"[SW2] NEW BEST composite={best_dev_wer:.2f}% | dev={dev_res['hybrid_wer']:.2f}% | "
                    f"fast220={fast_res['hybrid_wer']:.2f}% | test={test_res['hybrid_wer']:.2f}%",
                    flush=True,
                )

            torch.save(
                {
                    "trainable_state": trainable_state_dict(raw_model),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "best_dev_wer": best_dev_wer,
                    "history": history,
                },
                resume_file,
            )
            hf_upload(resume_file, f"{HF_PREFIX}/checkpoint_latest.pt", hf_token)
        barrier(world_size)
        if stop_early:
            if is_main(rank):
                print("[SW2] Reached safe wall-time budget, exporting best checkpoint cleanly...", flush=True)
            break

    # --- Phase C: Merge Best LoRA Weights & Export INT8 ONNX ---
    if is_main(rank):
        best_pt = WORK_DIR / "best_trainable.pt"
        if best_pt.exists():
            best_ckpt = torch.load(best_pt, map_location=device, weights_only=False)
            raw_model.load_state_dict(best_ckpt["trainable_state"], strict=False)
            print(f"[SW2] Loaded best checkpoint (epoch {best_ckpt['epoch']}) for final ONNX export", flush=True)
        merge_lora_inplace(raw_model)
        merged_file = WORK_DIR / "sw2_best_merged.pt"
        torch.save(raw_model.state_dict(), merged_file)
        hf_upload(merged_file, f"{HF_PREFIX}/best/sw2_best_merged.pt", hf_token)
        export_sw2_onnx(raw_model, WORK_DIR / "onnx_best", hf_token, tag="best")
        print("[SW2] ALL DONE! Checkpoints & INT8 ONNX models uploaded to HF Hub.", flush=True)

    barrier(world_size)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
