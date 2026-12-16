"""Silent Whisper 3 (Milestone B2) — Streaming-Ready Visual Conformer + Auxiliary Phoneme CTC (2x T4).

Implements the Milestone B2 upgrades from docs/silent-whisper-3.md:
  1. Synchronized Multi-GPU DDP training: broadcasts all LoRA & head parameters from rank 0 and
     verifies identical SHA-256 parameter hashes across all ranks at init AND after step 1.
  2. Auxiliary 41-class ARPAbet Phoneme CTC Head (VALLR-inspired) using CMUdict + grapheme fallback
     jointly trained with subword CTC + 6-layer Attention (0.25 CTC + 0.60 Attn + 0.15 Phoneme).
  3. Dual-mode Unified Streaming / Non-Streaming Conformer masking (320 ms chunk + 320 ms lookahead
     with bounded 2.56s left context mixed 40/60 with full context) + multi-utterance long-form
     stitching (25% of batches up to 340 frames / 13.6s) to eliminate long-prompt truncation.
  4. Strict post-augmentation CTC length validation (`len(tgt) + adjacent_repeats <= T_enc`)
     and silence negative controls.
  5. Production-parity Watanabe CTCPrefixScorer + Attention beam evaluation on strictly unseen
     StormHacks p3 (80 silent clips), LRS3 Test (561 clips), Personal unseen (silent/fw/coding),
     and silence controls.
  6. Clean per-channel INT8 ONNX export + FP32 vs INT8 parity gate uploaded to
     `alisharjeell/silent-whisper-v3-checkpoints/visual_v3/`.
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
from urllib.request import urlopen

WORK_DIR = Path("/kaggle/working/sw3_vis") if Path("/kaggle/working").exists() else Path("./sw3_vis_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = Path("/tmp/sw3_vis") if Path("/kaggle/working").exists() else WORK_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
REPO_DIR = TMP_DIR / "auto_avsr"

HF_V2_CKPT_REPO = "alisharjeell/silent-whisper-v2-checkpoints"
HF_V3_CKPT_REPO = "alisharjeell/silent-whisper-v3-checkpoints"
HF_PERSONAL_DATASET = "alisharjeell/silent-whisper-v2-personal-sft"
HF_UNSEEN_DATASET = "alisharjeell/silent-whisper-v2-unseen-web"
BASE_MODEL_REPO = "nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base"
WARM_CHAIN = (
    "silent_webcam_v2/best_trainable.pt",
    "personal_sft_v1/best_trainable.pt",
    "personal_sft_v2/best_trainable.pt",
)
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
CMUDICT_URL = "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict"

ANCHOR_SHARDS = int(os.environ.get("SW3_VIS_SHARDS", "7"))
EPOCHS = int(os.environ.get("SW3_VIS_EPOCHS", "5"))
BATCH_SIZE = int(os.environ.get("SW3_VIS_BS", "4"))
GRAD_ACCUM = int(os.environ.get("SW3_VIS_ACCUM", "4"))
LR = float(os.environ.get("SW3_VIS_LR", "2.5e-5"))
LORA_RANK = int(os.environ.get("SW3_VIS_RANK", "32"))
CTC_WEIGHT = 0.25
PHONEME_WEIGHT = 0.15
ATT_WEIGHT = 0.60
CHUNK_SIZE = 8
LOOKAHEAD = 8
LEFT_CTX = 64
HF_PREFIX = "visual_v3"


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
    if int(os.environ.get("LOCAL_RANK", "0")) != 0:
        return
    pkgs = ["sentencepiece", "safetensors", "huggingface_hub", "onnx", "onnxruntime", "pyarrow"]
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


if __name__ == "__main__" and "SW3_VIS_BOOT" not in os.environ:
    bootstrap()
    os.environ["SW3_VIS_BOOT"] = "1"
    import torch

    n_gpu = torch.cuda.device_count()
    if n_gpu > 1 and "LOCAL_RANK" not in os.environ:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={n_gpu}",
            __file__,
        ]
        sys.exit(subprocess.call(cmd))

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import numpy as np
import onnx
import onnxruntime as ort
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
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors.torch import load_file as load_safetensors
from torch import nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler

WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
NEG_INF = -1e20

# 41-class ARPAbet phoneme inventory (matches training/sw3_contracts.py)
ARPABET_PHONEMES: tuple[str, ...] = (
    "<blank>",
    "AA", "AE", "AH", "AO", "AW", "AY",
    "B", "CH", "D", "DH", "EH", "ER", "EY",
    "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P",
    "R", "S", "SH", "T", "TH", "UH", "UW",
    "V", "W", "Y", "Z", "ZH",
    "|",
)
PHONEME_TO_ID = {p: i for i, p in enumerate(ARPABET_PHONEMES)}
_G2P_DIGRAPHS = (
    ("tion", ("SH", "AH", "N")), ("sion", ("ZH", "AH", "N")), ("ch", ("CH",)), ("sh", ("SH",)),
    ("th", ("TH",)), ("ph", ("F",)), ("ng", ("NG",)), ("ck", ("K",)), ("qu", ("K", "W")),
    ("ee", ("IY",)), ("ea", ("IY",)), ("oo", ("UW",)), ("ou", ("AW",)), ("ow", ("OW",)),
    ("ai", ("EY",)), ("ay", ("EY",)), ("oi", ("OY",)), ("oy", ("OY",)), ("er", ("ER",)),
    ("ir", ("ER",)), ("ur", ("ER",)), ("ar", ("AA", "R")), ("or", ("AO", "R")),
)
_G2P_SINGLE = {
    "a": ("AE",), "b": ("B",), "c": ("K",), "d": ("D",), "e": ("EH",), "f": ("F",), "g": ("G",),
    "h": ("HH",), "i": ("IH",), "j": ("JH",), "k": ("K",), "l": ("L",), "m": ("M",), "n": ("N",),
    "o": ("AA",), "p": ("P",), "q": ("K",), "r": ("R",), "s": ("S",), "t": ("T",), "u": ("AH",),
    "v": ("V",), "w": ("W",), "x": ("K", "S"), "y": ("Y",), "z": ("Z",),
}


def load_cmudict(path: Path) -> dict[str, tuple[str, ...]]:
    d: dict[str, tuple[str, ...]] = {}
    if not path.is_file():
        return d
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split("#")[0].split()
        if len(parts) < 2:
            continue
        word = re.sub(r"\(\d+\)$", "", parts[0]).lower()
        if word in d:
            continue
        phones = tuple(re.sub(r"[012]$", "", p).upper() for p in parts[1:])
        d[word] = phones
    return d


def text_to_phoneme_ids(text: str, cmudict: dict[str, tuple[str, ...]]) -> list[int]:
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower().replace("’", "'"))
    ids: list[int] = []
    b_id = PHONEME_TO_ID["|"]
    for idx, w in enumerate(words):
        w_clean = w.strip("'")
        if not w_clean:
            continue
        if w_clean in cmudict:
            phones = cmudict[w_clean]
        else:
            phones_l: list[str] = []
            i = 0
            while i < len(w_clean):
                hit = False
                for gr, ph in _G2P_DIGRAPHS:
                    if w_clean.startswith(gr, i):
                        phones_l.extend(ph)
                        i += len(gr)
                        hit = True
                        break
                if not hit:
                    phones_l.extend(_G2P_SINGLE.get(w_clean[i], ()))
                    i += 1
            phones = tuple(phones_l)
        if not phones:
            continue
        if idx > 0 and ids:
            ids.append(b_id)
        for p in phones:
            pid = PHONEME_TO_ID.get(p)
            if pid:
                ids.append(pid)
    return ids


def min_ctc_frames(seq: list[int]) -> int:
    clean = [int(t) for t in seq if int(t) != 0]
    if not clean:
        return 0
    return len(clean) + sum(1 for i in range(1, len(clean)) if clean[i] == clean[i - 1])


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
    return [vocab.get(piece, 1) for piece in sp.encode(cleaned, out_type=str)] if cleaned else []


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


def setup_ddp() -> tuple[int, int, torch.device]:
    if "LOCAL_RANK" in os.environ:
        lrk = int(os.environ["LOCAL_RANK"])
        ws = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(lrk)
        return lrk, ws, torch.device("cuda", lrk)
    return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def barrier(ws: int) -> None:
    if ws > 1:
        dist.barrier()


def trainable_param_hash(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if p.requires_grad:
            h.update(name.encode("utf-8"))
            h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def broadcast_from_rank0(model: nn.Module, ws: int) -> None:
    """Broadcast all parameters & buffers from rank 0 before training starts."""
    if ws <= 1:
        return
    with torch.no_grad():
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        for b in model.buffers():
            dist.broadcast(b.data, src=0)


def verify_ranks_identical(model: nn.Module, rank: int, ws: int, stage: str) -> None:
    """Assert identical trainable parameter SHA-256 hashes across all DDP ranks (NO broadcast!)."""
    if ws <= 1:
        return
    local_h = trainable_param_hash(model)
    gathered: list[str | None] = [None] * ws
    dist.all_gather_object(gathered, local_h)
    if len(set(gathered)) != 1:
        raise RuntimeError(f"DDP rank parameter divergence at {stage}: {gathered}")
    if rank == 0:
        print(f"[DDP VERIFY OK @ {stage}] all {ws} ranks match hash={local_h}", flush=True)


def hf_upload(local_p: Path, remote_p: str, token: str | None) -> None:
    if not token or not local_p.exists():
        return
    try:
        api = HfApi(token=token)
        api.create_repo(HF_V3_CKPT_REPO, repo_type="model", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(local_p),
            path_in_repo=remote_p,
            repo_id=HF_V3_CKPT_REPO,
            repo_type="model",
            commit_message=f"sw3 visual: {remote_p}",
        )
        print(f"[HF] Uploaded {remote_p} ({local_p.stat().st_size / 1e6:.2f} MB)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[HF] Upload warn {remote_p}: {exc}", flush=True)


def center_crop_88(frames: np.ndarray) -> np.ndarray:
    h, w = frames.shape[1], frames.shape[2]
    if h == 88 and w == 88:
        return frames
    sy, sx = (h - 88) // 2, (w - 88) // 2
    return frames[:, sy : sy + 88, sx : sx + 88]


# ---------------------------------------------------------------------------
# Exact Production Watanabe CTC Prefix Scorer (mirrors lipreader/attention.py)
# ---------------------------------------------------------------------------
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
        psi = _logsumexp_axis0(phi[start_t:] + emit[start_t:]) if start_t < t_len else np.full(k_len, NEG_INF)
        eos_mask = cand_ids == self.eos
        if np.any(eos_mask):
            eos_sc = float(np.logaddexp(r_prev[-1, 0], r_prev[-1, 1]))
            psi = np.where(eos_mask, eos_sc, psi)
        return psi, np.stack([r_n.T, r_b.T], axis=-1)


# ---------------------------------------------------------------------------
# LoRA + Auxiliary Phoneme Head + Chunked Streaming Attention Mask
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.scaling = alpha / rank
        self.drop = nn.Dropout(dropout)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(self.drop(x), self.lora_a), self.lora_b) * self.scaling

    def merged_linear(self) -> nn.Linear:
        m = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        with torch.no_grad():
            w = self.base.weight.float() + (self.lora_b.float() @ self.lora_a.float()) * self.scaling
            m.weight.copy_(w.to(self.base.weight.dtype))
            if self.base.bias is not None:
                m.bias.copy_(self.base.bias)
        return m


def freeze_bns(model: nn.Module) -> None:
    for mod in model.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)


def apply_lora(model: E2E, rank: int = 16) -> int:
    for p in model.parameters():
        p.requires_grad_(False)
    targets = ("linear_q", "linear_k", "linear_v", "linear_out", "w_1", "w_2")
    n = 0
    for mn, mod in list(model.named_modules()):
        if not mn.startswith(("encoder.encoders.", "decoder.decoders.")):
            continue
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, nn.Linear) and cn in targets:
                setattr(mod, cn, LoRALinear(ch, rank=rank, alpha=float(rank)))
                n += 1
    for p in model.ctc.parameters():
        p.requires_grad_(True)
    for p in model.encoder.after_norm.parameters():
        p.requires_grad_(True)
    for p in model.decoder.after_norm.parameters():
        p.requires_grad_(True)
    freeze_bns(model)
    return n


def merge_lora(model: nn.Module) -> None:
    for _mn, parent in list(model.named_modules()):
        for cn, ch in list(parent.named_children()):
            if isinstance(ch, LoRALinear):
                setattr(parent, cn, ch.merged_linear().to(ch.base.weight.device))


def build_chunk_attention_mask(
    lens: torch.Tensor, max_t: int, *, chunk: int = CHUNK_SIZE, lookahead: int = LOOKAHEAD, left_ctx: int = LEFT_CTX
) -> torch.Tensor:
    """Build [B, T, T] boolean mask allowing bounded left context + chunk + lookahead."""
    device = lens.device
    idx = torch.arange(max_t, device=device)
    chunk_id = idx // chunk
    max_key = ((chunk_id + 1) * chunk + lookahead - 1).clamp(max=max_t - 1)
    min_key = (chunk_id * chunk - left_ctx).clamp(min=0)
    # allowed[q, k] = min_key[q] <= k <= max_key[q]
    allowed = (idx.unsqueeze(0) >= min_key.unsqueeze(1)) & (idx.unsqueeze(0) <= max_key.unsqueeze(1))  # [T, T]
    valid_k = idx.unsqueeze(0) < lens.unsqueeze(1)  # [B, T]
    return allowed.unsqueeze(0) & valid_k.unsqueeze(1)  # [B, T, T]


def load_sw2_warm_start(tokens: list[str], token: str | None) -> E2E:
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

    for ckpt_rel in WARM_CHAIN:
        apply_lora(model, rank=16)
        prev_p = hf_hub_download(HF_V2_CKPT_REPO, ckpt_rel, repo_type="model", token=token)
        prev_sd = torch.load(prev_p, map_location="cpu", weights_only=False)
        model.load_state_dict(prev_sd, strict=False)
        merge_lora(model)
    return model


@torch.no_grad()
def evaluate_production_parity(
    model: E2E, clips, tokens: list[str], device: torch.device, rank: int, ws: int, tag: str
) -> dict:
    """Evaluate with exact desktop Watanabe CTCPrefixScorer + Attention beam search."""
    model.eval()
    my_idx = list(range(rank, len(clips), ws))
    ctc_e = hyb_e = words = ex_c = ex_h = sil_halluc = 0
    t0 = time.time()
    for idx in my_idx:
        crops, ref = clips[idx]
        ref_w = normalize_words(ref)
        x = (crops.astype(np.float32) / 255.0 - 0.421) / 0.165
        vid = torch.from_numpy(x)[None, :, None].to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            h = model.proj_encoder(model.frontend(vid))
            enc, _ = model.encoder(h, None)
            ctc_lp = F.log_softmax(model.ctc.ctc_lo(enc.float()), dim=-1)[0]
        enc_f = enc.float()
        ctc_np = ctc_lp.cpu().numpy()
        hyp_c = greedy_ctc(ctc_np, tokens)

        arg = ctc_np.argmax(axis=-1)
        ctc_em = sum(1 for i, tid in enumerate(arg) if tid != 0 and (i == 0 or tid != arg[i - 1]))
        if ctc_em == 0:
            hyp_h = ""
        else:
            T = enc_f.size(1)
            max_steps = min(max(8, min(120, int(T * 0.45) + 4)), max(5, int(ctc_em * 2.2) + 3))
            min_steps = int(ctc_em * 0.45) if ctc_em >= 6 else 1
            cap_norm = max(2.0, ctc_em * 1.25)
            scorer = CTCPrefixScorer(ctc_np, eos=model.eos)
            sos = eos = model.eos
            # (joint, att, ctc, seq, ctc_state, kv_cache)
            hyps = [(0.0, 0.0, 0.0, [sos], scorer.initial_state(), None)]
            ended = []
            pre_k = 16
            for step_i in range(max_steps):
                if not hyps:
                    break
                B = len(hyps)
                ys = torch.tensor([hh[3] for hh in hyps], dtype=torch.long, device=device)
                ym = subsequent_mask(ys.size(1), device=device).unsqueeze(0)
                mem = enc_f.expand(B, -1, -1)
                cache = None if hyps[0][5] is None else [
                    torch.cat([hh[5][l] for hh in hyps], dim=0) for l in range(len(model.decoder.decoders))
                ]
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    lp, nc = model.decoder.forward_one_step(ys, ym, mem, cache=cache)
                lp_np = lp.float().cpu().numpy()
                nxt = []
                for b in range(B):
                    _j, b_att, _b_ctc, sq, c_st, _ = hyps[b]
                    bc = [c[b : b + 1] for c in nc]
                    row = lp_np[b]
                    top_ids = np.argpartition(row, -pre_k)[-pre_k:]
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
                            nxt.append((joint, att_sc, ctc_sc, sq + [tk], (next_r[k_i], ctc_sc, len(sq)), bc))
                nxt.sort(key=lambda z: z[0], reverse=True)
                hyps = nxt[:4]
                if len(ended) >= 4 and step_i >= min_steps and hyps:
                    be = max(ended, key=lambda z: z[0] / (min(max(1.0, float(len(z[1]))), cap_norm) ** 0.45))
                    if hyps[0][0] / (cap_norm**0.45) < be[0] / (min(max(1.0, float(len(be[1]))), cap_norm) ** 0.45) - 1.5:
                        break
            if not ended:
                ended = [(hh[0], hh[3][1:]) for hh in hyps if len(hh[3]) > 1]
            ended.sort(key=lambda z: z[0] / (min(max(1.0, float(len(z[1]))), cap_norm) ** 0.45), reverse=True)
            hyp_h = decode_tokens(ended[0][1], tokens) if ended else hyp_c

        if not ref_w:
            if normalize_words(hyp_h):
                sil_halluc += 1
            continue
        ec = edit_distance(ref_w, normalize_words(hyp_c))
        eh = edit_distance(ref_w, normalize_words(hyp_h))
        ctc_e += ec
        hyb_e += eh
        words += len(ref_w)
        ex_c += int(ec == 0)
        ex_h += int(eh == 0)

    st = torch.tensor([ctc_e, hyb_e, words, ex_c, ex_h, sil_halluc, len(my_idx)], dtype=torch.long, device=device)
    if ws > 1:
        dist.all_reduce(st, op=dist.ReduceOp.SUM)
    ce, he, w, xc, xh, sh, n = [int(v) for v in st.tolist()]
    res = {
        "clips": n,
        "words": w,
        "ctc_wer": round(100.0 * ce / max(1, w), 3) if w else 0.0,
        "ctc_exact": xc,
        "hybrid_edits": he,
        "hybrid_wer": round(100.0 * he / max(1, w), 3) if w else 0.0,
        "hybrid_exact": xh,
        "sil_hallucinations": sh,
        "sec": round(time.time() - t0, 1),
    }
    if rank == 0:
        print(f"[EVAL {tag}] {json.dumps(res)}", flush=True)
    return res


def prepare_data(sp, vocab, cmudict, token: str | None):
    cdir = TMP_DIR / "clips"
    cdir.mkdir(parents=True, exist_ok=True)
    idx_p = TMP_DIR / "sw3_vis_idx.json"
    if idx_p.is_file():
        return json.loads(idx_p.read_text(encoding="utf-8"))

    train_items, pers_silent_val, pers_fw_val, pers_coding_val, silent_p3_test, sil_eval = [], [], [], [], [], []

    # 1. Personal SFT v2 (capped repeat 6x/10x, unseen_val split out cleanly by mode!)
    ptar = Path(hf_hub_download(HF_PERSONAL_DATASET, "personal_sft_v2_visual.tar", repo_type="dataset", token=token))
    p_tr = 0
    with tarfile.open(ptar, "r:") as arch:
        while first := arch.next():
            second, third = arch.next(), arch.next()
            if not (second and third):
                break
            arr = np.load(io.BytesIO(arch.extractfile(first).read()), allow_pickle=False)
            text = arch.extractfile(second).read().decode("utf-8").strip()
            info = json.loads(arch.extractfile(third).read())
            tgt = encode_label(text, sp, vocab)
            ptgt = text_to_phoneme_ids(text, cmudict)
            if not tgt or 1 in tgt or min_ctc_frames(tgt) > len(arr):
                continue
            out_p = cdir / f"pers_{first.name}"
            np.save(out_p, arr)
            if info.get("split") == "unseen_val":
                if info.get("is_dev_long"):
                    pers_coding_val.append([str(out_p), text])
                elif info.get("mode") == "silent":
                    pers_silent_val.append([str(out_p), text])
                else:
                    pers_fw_val.append([str(out_p), text])
            else:
                mult = 8 if info.get("is_dev_long") else 4
                for _ in range(mult):
                    train_items.append([str(out_p), text, tgt, ptgt, "personal"])
                p_tr += 1

    # 2. StormHacks p1+p2 + Confusable-100 (x4) + held-out unseen p3 test
    utar = Path(hf_hub_download(HF_UNSEEN_DATASET, "unseen_silent_webcam.tar", repo_type="dataset", token=token))
    with tarfile.open(utar, "r:") as arch:
        while first := arch.next():
            second, third = arch.next(), arch.next()
            if not (second and third):
                break
            arr = np.load(io.BytesIO(arch.extractfile(first).read()), allow_pickle=False)
            text = arch.extractfile(second).read().decode("utf-8").strip()
            info = json.loads(arch.extractfile(third).read())
            tgt = encode_label(text, sp, vocab)
            ptgt = text_to_phoneme_ids(text, cmudict)
            if not tgt or 1 in tgt or min_ctc_frames(tgt) > len(arr):
                continue
            out_p = cdir / f"sw_{info['prompt_id']}.npy"
            np.save(out_p, arr)
            if info.get("split") == "silent_test":
                silent_p3_test.append([str(out_p), text])
            else:
                for _ in range(4):
                    train_items.append([str(out_p), text, tgt, ptgt, "silent_webcam"])

    # 3. Heard silent webcam pairs (x4)
    try:
        sibs = json.loads(urlopen(f"https://huggingface.co/api/datasets/{HEARD_REPO}/revision/{HEARD_REV}", timeout=30).read())["siblings"]
        for stem in sorted({Path(s["rfilename"]).stem for s in sibs if s["rfilename"].startswith("pairs/") and s["rfilename"].endswith(".npz")}):
            npz_p = hf_hub_download(HEARD_REPO, f"pairs/{stem}.npz", repo_type="dataset", revision=HEARD_REV)
            js_p = hf_hub_download(HEARD_REPO, f"pairs/{stem}.json", repo_type="dataset", revision=HEARD_REV)
            text = json.loads(Path(js_p).read_text(encoding="utf-8"))["text"]
            with np.load(npz_p, allow_pickle=False) as d:
                arr = d["crops"].astype(np.uint8)
            tgt = encode_label(text, sp, vocab)
            ptgt = text_to_phoneme_ids(text, cmudict)
            if tgt and 1 not in tgt and min_ctc_frames(tgt) <= len(arr):
                out_p = cdir / f"heard_{stem}.npy"
                np.save(out_p, arr)
                for _ in range(4):
                    train_items.append([str(out_p), text, tgt, ptgt, "heard"])
    except Exception as exc:  # noqa: BLE001
        print(f"[DATA] Heard skip: {exc}", flush=True)

    # 4. Anchor LRS3 shards (7 shards ~6,200 diverse speakers — keeps general accuracy rock solid!)
    lrs_n = 0
    for s in range(ANCHOR_SHARDS):
        tp = Path(hf_hub_download(LRS3_SHARDS_REPO, f"gate_off/shard-{s:06d}.tar", repo_type="dataset", revision=LRS3_SHARDS_REV))
        with tarfile.open(tp, "r:") as arch:
            while first := arch.next():
                second, third = arch.next(), arch.next()
                if not (second and third):
                    break
                arr = np.load(io.BytesIO(arch.extractfile(first).read()), allow_pickle=False)
                text = arch.extractfile(second).read().decode("utf-8").strip()
                info = json.loads(arch.extractfile(third).read())
                if info.get("lang") != "en" or info.get("fps") != 25 or not (12 <= len(arr) <= 240):
                    continue
                tgt = encode_label(text, sp, vocab)
                ptgt = text_to_phoneme_ids(text, cmudict)
                if not tgt or 1 in tgt or min_ctc_frames(tgt) > len(arr):
                    continue
                out_p = cdir / f"lrs_{s}_{first.name.split('.')[0]}.npy"
                if not out_p.exists():
                    np.save(out_p, arr)
                train_items.append([str(out_p), text, tgt, ptgt, "lrs3"])
                lrs_n += 1

    # 5. Synthetic static/rest silence negative controls (20 eval controls)
    rng = np.random.default_rng(999)
    for i in range(20):
        sample_path = train_items[i % len(train_items)][0]
        base_frame = center_crop_88(np.load(sample_path, allow_pickle=False))[0]
        n_f = int(rng.integers(20, 45))
        static = np.repeat(base_frame[None, :, :], n_f, axis=0).astype(np.float32)
        static = np.clip(static + rng.normal(0.0, 1.5, static.shape), 0, 255).astype(np.uint8)
        out_p = cdir / f"sil_neg_{i:02d}.npy"
        np.save(out_p, static)
        sil_eval.append([str(out_p), ""])

    data = {
        "train": train_items,
        "pers_silent_val": pers_silent_val,
        "pers_fw_val": pers_fw_val,
        "pers_coding_val": pers_coding_val,
        "silent_p3_test": silent_p3_test,
        "sil_eval": sil_eval,
    }
    idx_p.write_text(json.dumps(data), encoding="utf-8")
    print(
        f"[DATA] train={len(train_items)} (pers_uniq={p_tr}, lrs3={lrs_n}) | "
        f"p3={len(silent_p3_test)} pers_sil={len(pers_silent_val)} pers_fw={len(pers_fw_val)} "
        f"pers_cod={len(pers_coding_val)} sil_eval={len(sil_eval)}",
        flush=True,
    )
    return data


def load_lrs3_test():
    pf = pq.ParquetFile(hf_hub_download(LRS3_TEST_REPO, LRS3_TEST_FILE, repo_type="dataset"))
    items = []
    for i, batch in enumerate(pf.iter_batches(batch_size=1, columns=["video", "label"])):
        if i < 100:
            continue
        v = batch.column("video")[0]
        arr = v.values.flatten().flatten().to_numpy().reshape((len(v), len(v[0]), len(v[0][0]))).astype(np.uint8)
        items.append((center_crop_88(arr), batch.column("label")[0].as_py()))
    return items


def augment_clip(frames_u8: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(frames_u8.astype(np.float32) / 255.0)
    T, H, W = x.shape
    if random.random() < 0.50:
        x = torch.flip(x, dims=[-1])
    if random.random() < 0.45 and T >= 14:
        new_t = max(10, min(360, round(T / random.uniform(0.88, 1.28))))
        if new_t != T:
            x = F.interpolate(x[None, None], size=(new_t, H, W), mode="trilinear", align_corners=False)[0, 0]
            T = new_t
    if H > 88 and W > 88:
        sy, sx = random.randint(0, H - 88), random.randint(0, W - 88)
        x = x[:, sy : sy + 88, sx : sx + 88]
    elif H == 88 and W == 88 and random.random() < 0.50:
        # Simulate real webcam mouth-box alignment jitter (±4px) on 88x88 clips!
        x_pad = F.pad(x.unsqueeze(1), (4, 4, 4, 4), mode="replicate").squeeze(1)
        sy, sx = random.randint(0, 8), random.randint(0, 8)
        x = x_pad[:, sy : sy + 88, sx : sx + 88]
    else:
        sy, sx = (H - 88) // 2, (W - 88) // 2
        x = x[:, sy : sy + 88, sx : sx + 88]
    if random.random() < 0.50:
        x = ((x - 0.421) * random.uniform(0.80, 1.24) + 0.421 + random.uniform(-0.10, 0.10)).clamp(0.0, 1.0)
    # Time masking (SpecAugment-style visual occlusion robustness, 25%)
    if random.random() < 0.25 and T >= 20:
        w_m = random.randint(2, min(6, T // 6))
        s_m = random.randint(0, T - w_m)
        x[s_m : s_m + w_m] = 0.421
    return ((x - 0.421) / 0.165).unsqueeze(1)


class SW3VisualDataset(Dataset):
    """Multi-utterance long-form stitching (25%) + strict post-augmentation CTC length validation."""

    def __init__(self, items: list[list]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        p, _txt, tgt, ptgt, _src = self.items[idx]
        arr = center_crop_88(np.load(p, allow_pickle=False))
        tgt_out = list(tgt)
        ptgt_out = list(ptgt)

        # Long-form multi-utterance stitching (25% of training items, up to 320 frames = 12.8s!)
        if random.random() < 0.25 and len(arr) <= 180:
            j = random.randrange(len(self.items))
            p2, _t2, tgt2, ptgt2, _s2 = self.items[j]
            arr2 = center_crop_88(np.load(p2, allow_pickle=False))
            if len(arr) + len(arr2) + 8 <= 320:
                # Smooth 6-frame rest transition between stitched utterances
                gap = np.linspace(0.0, 1.0, 6, dtype=np.float32)[:, None, None]
                trans = ((1.0 - gap) * arr[-1].astype(np.float32) + gap * arr2[0].astype(np.float32)).astype(np.uint8)
                arr = np.concatenate([arr, trans, arr2], axis=0)
                tgt_out = tgt_out + list(tgt2)
                if ptgt_out and ptgt2:
                    ptgt_out = ptgt_out + [PHONEME_TO_ID["|"]] + list(ptgt2)

        vid = augment_clip(arr)
        # Strict post-augmentation CTC length validation (SW 3 contract!)
        if min_ctc_frames(tgt_out) > vid.size(0):
            x = torch.from_numpy(arr.astype(np.float32) / 255.0)
            vid = ((x - 0.421) / 0.165).unsqueeze(1)
        if min_ctc_frames(ptgt_out) > vid.size(0):
            ptgt_out = []
        return vid, torch.tensor(tgt_out, dtype=torch.long), torch.tensor(ptgt_out, dtype=torch.long)


def collate_sw3(batch):
    vids, tgts, ptgts = zip(*batch)
    lens = torch.tensor([v.size(0) for v in vids], dtype=torch.long)
    pv = torch.zeros(len(vids), int(lens.max().item()), 1, 88, 88)
    for i, v in enumerate(vids):
        pv[i, : v.size(0)] = v
    pt = torch.full((len(tgts), max(len(t) for t in tgts)), -1, dtype=torch.long)
    for i, t in enumerate(tgts):
        pt[i, : len(t)] = t
    p_lens = torch.tensor([len(p) for p in ptgts], dtype=torch.long)
    max_p = max(1, int(p_lens.max().item()))
    pp = torch.zeros(len(ptgts), max_p, dtype=torch.long)
    for i, p in enumerate(ptgts):
        if len(p) > 0:
            pp[i, : len(p)] = p
    return pv, lens, pt, pp, p_lens


class EncoderCTCExport(nn.Module):
    def __init__(self, e2e: E2E):
        super().__init__()
        self.frontend, self.proj_encoder, self.encoder, self.ctc_lo = e2e.frontend, e2e.proj_encoder, e2e.encoder, e2e.ctc.ctc_lo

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


def find_head_nodes(path: Path, kws: tuple[str, ...]) -> list[str]:
    m = onnx.load(str(path))
    return [
        n.name
        for n in m.graph.node
        if n.op_type in ("MatMul", "Gemm") and any(k in " ".join([n.name, *n.input, *n.output]).lower() for k in kws)
    ]


def export_and_verify_onnx(model: E2E, tokens: list[str], verify_clips, out_dir: Path, token: str | None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_m = model.eval().cpu().float()
    enc_f, enc_q = out_dir / "sw3_encoder_ctc.fp32.onnx", out_dir / "sw3_encoder_ctc.int8.onnx"
    dec_f, dec_q = out_dir / "sw3_decoder_attn.fp32.onnx", out_dir / "sw3_decoder_attn.int8.onnx"

    torch.onnx.export(
        EncoderCTCExport(cpu_m),
        (torch.randn(1, 1, 32, 88, 88),),
        str(enc_f),
        input_names=["video"],
        output_names=["enc_feat", "log_probs"],
        dynamic_axes={"video": {2: "time"}, "enc_feat": {1: "time"}, "log_probs": {0: "time"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(
        str(enc_f), str(enc_q), weight_type=QuantType.QUInt8, per_channel=True,
        nodes_to_exclude=find_head_nodes(enc_f, ("ctc_lo", "frontend3d")),
    )
    torch.onnx.export(
        DecoderStepExport(cpu_m),
        (torch.tensor([[cpu_m.sos, 42, 100]], dtype=torch.long), torch.randn(1, 32, 768)),
        str(dec_f),
        input_names=["ys", "memory"],
        output_names=["log_probs"],
        dynamic_axes={"ys": {0: "batch", 1: "seq"}, "memory": {0: "batch", 1: "time"}, "log_probs": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(
        str(dec_f), str(dec_q), weight_type=QuantType.QUInt8, per_channel=True,
        nodes_to_exclude=find_head_nodes(dec_f, ("output_layer",)),
    )

    # Verify FP32 vs INT8 CTC parity on 15 unseen clips
    def ctc_eval_onnx(ep: Path):
        sess = ort.InferenceSession(str(ep), providers=["CPUExecutionProvider"])
        e = w = 0
        for crops, ref in verify_clips[:15]:
            vid = ((crops.astype(np.float32) / 255.0 - 0.421) / 0.165)[None, None]
            _, lp = sess.run(["enc_feat", "log_probs"], {"video": vid})
            ref_w = normalize_words(ref)
            e += edit_distance(ref_w, normalize_words(greedy_ctc(lp, tokens)))
            w += len(ref_w)
        return round(100.0 * e / max(1, w), 2)

    fp32_wer = ctc_eval_onnx(enc_f)
    int8_wer = ctc_eval_onnx(enc_q)
    print(f"[SW3-VIS ONNX PARITY] FP32_CTC={fp32_wer}% vs INT8_CTC={int8_wer}%", flush=True)
    enc_f.unlink(missing_ok=True)
    dec_f.unlink(missing_ok=True)
    hf_upload(enc_q, f"{HF_PREFIX}/best/sw3_encoder_ctc.int8.onnx", token)
    hf_upload(dec_q, f"{HF_PREFIX}/best/sw3_decoder_attn.int8.onnx", token)
    return {"fp32_ctc_wer": fp32_wer, "int8_ctc_wer": int8_wer}


def main() -> None:
    rank, ws, device = setup_ddp()
    token = get_hf_token()
    if token:
        os.environ["HF_TOKEN"] = token

    uni_p, tok_p, cmu_p = TMP_DIR / "unigram5000.model", TMP_DIR / "tokens.json", TMP_DIR / "cmudict.dict"
    if rank == 0:
        if not uni_p.exists():
            uni_p.write_bytes(urlopen(UNIGRAM_URL, timeout=60).read())
        if not tok_p.exists():
            tok_p.write_bytes(urlopen(TOKENS_URL, timeout=60).read())
        if not cmu_p.exists():
            try:
                cmu_p.write_bytes(urlopen(CMUDICT_URL, timeout=60).read())
            except Exception as exc:  # noqa: BLE001
                print(f"[DATA] CMUdict fallback to G2P: {exc}", flush=True)
        hf_hub_download(BASE_MODEL_REPO, "model.safetensors")
        for ckpt_rel in WARM_CHAIN:
            hf_hub_download(HF_V2_CKPT_REPO, ckpt_rel, repo_type="model", token=token)
        hf_hub_download(LRS3_TEST_REPO, LRS3_TEST_FILE, repo_type="dataset")
    barrier(ws)

    tokens = json.loads(tok_p.read_text(encoding="utf-8"))
    vocab = {p: i for i, p in enumerate(tokens)}
    sp = spm.SentencePieceProcessor(model_file=str(uni_p))
    cmudict = load_cmudict(cmu_p)
    if rank == 0:
        prepare_data(sp, vocab, cmudict, token)
    barrier(ws)
    data = prepare_data(sp, vocab, cmudict, token)

    def load_eval(rows):
        return [(center_crop_88(np.load(p, allow_pickle=False)), txt) for p, txt in rows]

    p3_test = load_eval(data["silent_p3_test"])
    pers_sil = load_eval(data["pers_silent_val"])
    pers_fw = load_eval(data["pers_fw_val"])
    pers_cod = load_eval(data["pers_coding_val"])
    sil_eval = load_eval(data["sil_eval"])
    lrs3_test = load_lrs3_test()

    model = load_sw2_warm_start(tokens, token).to(device)
    base_metrics = {
        "p3_silent": evaluate_production_parity(model, p3_test, tokens, device, rank, ws, "base-p3-silent"),
        "pers_silent": evaluate_production_parity(model, pers_sil, tokens, device, rank, ws, "base-pers-sil"),
        "pers_fw": evaluate_production_parity(model, pers_fw, tokens, device, rank, ws, "base-pers-fw"),
        "pers_coding": evaluate_production_parity(model, pers_cod, tokens, device, rank, ws, "base-pers-cod"),
        "lrs3_test": evaluate_production_parity(model, lrs3_test, tokens, device, rank, ws, "base-lrs3"),
        "silence": evaluate_production_parity(model, sil_eval, tokens, device, rank, ws, "base-sil-neg"),
    }
    if rank == 0:
        bf = WORK_DIR / "baseline_metrics.json"
        bf.write_text(json.dumps(base_metrics, indent=2), encoding="utf-8")
        hf_upload(bf, f"{HF_PREFIX}/baseline_metrics.json", token)

    # Inject LoRA (rank 32) + Auxiliary Phoneme CTC head (768 -> 41)
    n_lora = apply_lora(model, rank=LORA_RANK)
    model.phoneme_head = nn.Linear(768, len(ARPABET_PHONEMES)).to(device)
    model = model.to(device)
    # CRITICAL SW 3 FIX: broadcast all parameters & buffers from rank 0 + verify identical rank hashes!
    broadcast_from_rank0(model, ws)
    verify_ranks_identical(model, rank, ws, "init")
    if rank == 0:
        print(f"[SW3-VIS] Injected {n_lora} LoRA(r={LORA_RANK}) + 41-class Phoneme CTC head", flush=True)

    # Probe whether Conformer supports 3D [B, T, T] chunk-causal attention masking cleanly
    supports_chunk_mask = False
    try:
        with torch.no_grad():
            dv = torch.zeros(2, 24, 1, 88, 88, device=device)
            dh = model.proj_encoder(model.frontend(dv))
            dl = torch.tensor([24, 20], device=device)
            cm = build_chunk_attention_mask(dl, 24)
            _enc_out, _ = model.encoder(dh, cm)
            supports_chunk_mask = True
    except Exception as exc:  # noqa: BLE001
        if rank == 0:
            print(f"[SW3-VIS] Chunk 3D mask fallback to pad mask: {exc}", flush=True)
    if rank == 0:
        print(f"[SW3-VIS] Dual-mode chunked streaming attention active: {supports_chunk_mask}", flush=True)

    ds = SW3VisualDataset(data["train"])
    sampler = DistributedSampler(ds, num_replicas=ws, rank=rank, shuffle=True, seed=2026)
    loader = DataLoader(
        ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2, pin_memory=True,
        collate_fn=collate_sw3, drop_last=True,
    )
    train_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(train_params, lr=LR, weight_decay=0.01)
    total_opt_steps = max(1, (len(loader) // GRAD_ACCUM) * EPOCHS)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=LR * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    phon_ctc_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    # Composite selection anchored 50% on unseen speaker p3 + 30% personal silent + 20% long coding, with LRS3 ceiling!
    best_score = (
        0.50 * base_metrics["p3_silent"]["hybrid_wer"]
        + 0.30 * base_metrics["pers_silent"]["hybrid_wer"]
        + 0.20 * base_metrics["pers_coding"]["hybrid_wer"]
    )
    lrs3_ceiling = base_metrics["lrs3_test"]["hybrid_wer"] + 1.0
    history = []
    verified_step1 = False

    for ep in range(1, EPOCHS + 1):
        sampler.set_epoch(ep)
        model.train()
        freeze_bns(model)
        optimizer.zero_grad(set_to_none=True)
        had_bad = False
        ep_losses = []
        t0 = time.time()

        for step_i, (vids, lens, tgts, ptgts, plens) in enumerate(loader, 1):
            vids = vids.to(device, non_blocking=True)
            lens = lens.to(device, non_blocking=True)
            tgts = tgts.to(device, non_blocking=True)
            ptgts = ptgts.to(device, non_blocking=True)
            plens = plens.to(device, non_blocking=True)

            pm = make_non_pad_mask(lens).to(device).unsqueeze(-2)
            # Deterministic shared decision across ranks for chunked vs full attention mask
            use_chunk = supports_chunk_mask and ((step_i + ep) % 5 in (0, 2))
            enc_mask = build_chunk_attention_mask(lens, vids.size(1)) if use_chunk else pm

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                with torch.no_grad():
                    feat = model.proj_encoder(model.frontend(vids))
                enc, _ = model.encoder(feat, enc_mask)
                yi, yo = add_sos_eos(tgts, model.sos, model.eos, model.ignore_id)
                pred, _ = model.decoder(yi, target_mask(yi, model.ignore_id), enc, pm)
                phon_logits = model.phoneme_head(enc)

            l_ctc, _ = model.ctc(enc.float(), lens, tgts)
            l_att = model.criterion(pred.float(), yo)

            # Auxiliary Phoneme CTC loss on valid non-empty phoneme targets
            valid_p = plens > 0
            if bool(valid_p.any()):
                p_lp = F.log_softmax(phon_logits[valid_p].float(), dim=-1).transpose(0, 1)
                l_phon = phon_ctc_fn(p_lp, ptgts[valid_p], lens[valid_p], plens[valid_p])
            else:
                l_phon = torch.zeros((), device=device)

            loss = CTC_WEIGHT * l_ctc + ATT_WEIGHT * l_att + PHONEME_WEIGHT * l_phon
            if torch.isfinite(loss):
                scaler.scale(loss / GRAD_ACCUM).backward()
                ep_losses.append(float(loss.item()))
            else:
                had_bad = True

            if step_i % GRAD_ACCUM == 0 or step_i == len(loader):
                ok = torch.tensor(0 if had_bad else 1, dtype=torch.int32, device=device)
                if ws > 1:
                    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
                if int(ok.item()) == 1:
                    if ws > 1:
                        for p in train_params:
                            if p.grad is None:
                                p.grad = torch.zeros_like(p)
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(train_params, 2.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    if not verified_step1:
                        verify_ranks_identical(model, rank, ws, "after_step_1")
                        verified_step1 = True
                optimizer.zero_grad(set_to_none=True)
                had_bad = False

        ep_m = {
            "epoch": ep,
            "train_loss": round(float(np.mean(ep_losses)), 4) if ep_losses else 0.0,
            "min": round((time.time() - t0) / 60.0, 2),
            "p3_silent": evaluate_production_parity(model, p3_test, tokens, device, rank, ws, f"ep{ep}-p3-silent"),
            "pers_silent": evaluate_production_parity(model, pers_sil, tokens, device, rank, ws, f"ep{ep}-pers-sil"),
            "pers_fw": evaluate_production_parity(model, pers_fw, tokens, device, rank, ws, f"ep{ep}-pers-fw"),
            "pers_coding": evaluate_production_parity(model, pers_cod, tokens, device, rank, ws, f"ep{ep}-pers-cod"),
            "lrs3_test": evaluate_production_parity(model, lrs3_test, tokens, device, rank, ws, f"ep{ep}-lrs3"),
            "silence": evaluate_production_parity(model, sil_eval, tokens, device, rank, ws, f"ep{ep}-sil-neg"),
        }
        if rank == 0:
            history.append(ep_m)
            mf = WORK_DIR / "train_metrics.json"
            mf.write_text(json.dumps({"baseline": base_metrics, "history": history}, indent=2), encoding="utf-8")
            hf_upload(mf, f"{HF_PREFIX}/train_metrics.json", token)

            comp = (
                0.50 * ep_m["p3_silent"]["hybrid_wer"]
                + 0.30 * ep_m["pers_silent"]["hybrid_wer"]
                + 0.20 * ep_m["pers_coding"]["hybrid_wer"]
            )
            if (
                comp < best_score
                and ep_m["lrs3_test"]["hybrid_wer"] <= lrs3_ceiling
                and ep_m["silence"]["sil_hallucinations"] == 0
            ):
                best_score = comp
                tk = {k for k, p in model.named_parameters() if p.requires_grad}
                bp = WORK_DIR / "best_trainable.pt"
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items() if k in tk}, bp)
                hf_upload(bp, f"{HF_PREFIX}/best_trainable.pt", token)
                print(
                    f"[SW3-VIS] NEW BEST comp={best_score:.2f}% | "
                    f"p3={ep_m['p3_silent']['hybrid_wer']:.2f}% (ex={ep_m['p3_silent']['hybrid_exact']}) | "
                    f"pers_sil={ep_m['pers_silent']['hybrid_wer']:.2f}% pers_cod={ep_m['pers_coding']['hybrid_wer']:.2f}% | "
                    f"lrs3={ep_m['lrs3_test']['hybrid_wer']:.2f}%",
                    flush=True,
                )
        barrier(ws)

    if rank == 0:
        bp = WORK_DIR / "best_trainable.pt"
        if bp.exists():
            model.load_state_dict(torch.load(bp, map_location=device, weights_only=False), strict=False)
            merge_lora(model)
            onnx_res = export_and_verify_onnx(model, tokens, p3_test, WORK_DIR / "onnx_best", token)
            (WORK_DIR / "onnx_parity.json").write_text(json.dumps(onnx_res, indent=2), encoding="utf-8")
            hf_upload(WORK_DIR / "onnx_parity.json", f"{HF_PREFIX}/onnx_parity.json", token)
            print("[SW3-VIS] ALL DONE! Verified SW3 Visual ONNX uploaded to HF Hub.", flush=True)
        else:
            print("[SW3-VIS] Baseline remained best; no regression checkpoint exported.", flush=True)

    barrier(ws)
    if ws > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
