"""Silent Whisper 4 — Experiment 2 Visual Trainer (2x T4 DDP).

Upgrades over Exp 1 (per docs/silent-whisper-4.md Experiment 4 + Track A2 Quant Audit):
  1. Scales Shofo Talking Head EN 5x (`shofo_scale_250.tar`: ~2,018 HD training utterances across
     238 unique creators, keeping the EXACT SAME 12 held-out `shofo_dev` creators / 109 clips).
  2. Unfreezes top 4 Conformer encoder blocks (`encoder.encoders.8..11`) + top 2 Attention
     decoder layers (`decoder.decoders.4..5`) + `decoder.output_layer` + `ctc` with differential
     learning rates (1.2e-5 unfrozen full-rank layers, 3.5e-5 LoRA r=24 on lower blocks 0..7)
     and a 5% linear warmup + cosine decay schedule, keeping all BatchNorm layers frozen.
  3. Built-in Track A2 Selective Quantization Benchmark at export time:
     Exports FP32 encoder, Selective QInt8 encoder (excluding frontend3d, ctc_lo, conv_module,
     and top 4 unfrozen blocks encoders.8..11), and Legacy QUInt8 encoder, measuring FULL HYBRID
     BEAM WER + CPU latency on `p3_all` & `p3_unseen` before uploading to PRIVATE
     `alisharjeell/silent-whisper-v4-checkpoints/exp2_unfreeze_shofo250/best/`.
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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np

# ── Shared v4 contract helpers (safe to import locally without PyTorch) ──────────────────────

STITCH_REQUIRED_KEYS = ("speaker_id", "session_id", "camera_id", "mode")


def _clean_part(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    return "" if (not s or s.lower() in {"unknown", "none", "null", "na"}) else s


def infer_explicit_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    out = dict(meta)
    src = _clean_part(out.get("source"))
    pid = _clean_part(out.get("prompt_id") or out.get("id"))
    spk = _clean_part(out.get("speaker_id"))
    if not spk:
        legacy = _clean_part(out.get("speaker"))
        if legacy:
            spk = (
                f"storm_{legacy.lower()}"
                if (src == "stormhacks_silent" or pid.startswith("storm_"))
                else legacy.lower()
            )
        elif pid.startswith("storm_"):
            parts = pid.split("_")
            if len(parts) >= 2 and re.fullmatch(r"p\d+", parts[1].lower()):
                spk = f"storm_{parts[1].lower()}"
    sess = _clean_part(out.get("session_id") or out.get("session_key"))
    if not sess and spk and src == "stormhacks_silent":
        sess = f"{spk}_s1"
    cam = _clean_part(out.get("camera_id"))
    if not cam and spk and src in {"stormhacks_silent", "confusable_100"}:
        cam = f"{spk}_cam"
    mode = _clean_part(out.get("mode"))
    if not mode and src in {"stormhacks_silent", "confusable_100", "heard"}:
        mode = "silent"
    if spk:
        out["speaker_id"] = spk
    if sess:
        out["session_id"] = sess
    if cam:
        out["camera_id"] = cam
    if mode:
        out["mode"] = mode
    return out


def make_stitch_key(meta: dict[str, Any]) -> str | None:
    if meta.get("allow_stitch") is False:
        return None
    parts = [_clean_part(meta.get(k)) for k in STITCH_REQUIRED_KEYS]
    if any(not p for p in parts):
        return None
    return "|".join(parts)


def verify_source_counts(loaded: dict[str, int], required: dict[str, int]) -> None:
    missing = [
        f"{k}: {loaded.get(k, 0)} < {v}"
        for k, v in required.items()
        if loaded.get(k, 0) < v
    ]
    if missing:
        raise RuntimeError(
            "[SW4-EXP2] Required data source(s) dropped below minimum: " + "; ".join(missing)
        )


def build_stormhacks_entry(info: dict[str, Any]) -> tuple[str | None, int, str]:
    m = infer_explicit_metadata(info)
    spk = _clean_part(m.get("speaker_id"))
    stitch_key = make_stitch_key(m)
    if spk in {"storm_p1", "storm_p2"}:
        return stitch_key, 8, f"stormhacks_{spk}"
    return stitch_key, 6, _clean_part(m.get("source")) or "silent_webcam"


# ── Kaggle 2x T4 Training Configuration ──────────────────────────────────────────────────────

WORK_DIR = Path("/kaggle/working/sw4_exp2") if Path("/kaggle/working").exists() else Path("./sw4_exp2_work")
TMP_DIR = Path("/tmp/sw4_exp2") if Path("/kaggle/working").exists() else WORK_DIR / "tmp"
REPO_DIR = TMP_DIR / "auto_avsr"

HF_V4_CKPT_REPO = "alisharjeell/silent-whisper-v4-checkpoints"
HF_PERSONAL_DATASET = "alisharjeell/silent-whisper-v2-personal-sft"
HF_UNSEEN_DATASET = "alisharjeell/silent-whisper-v2-unseen-web"
HF_SHOFO_PILOT_DATASET = "alisharjeell/silent-whisper-v4-shofo-pilot"
SHOFO_TAR_NAME = os.environ.get("SW4_SHOFO_TAR", "shofo_scale_250.tar")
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
CMUDICT_URL = "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict"

ANCHOR_SHARDS = int(os.environ.get("SW4_SHARDS", "6"))
SHOFO_MULT = int(os.environ.get("SW4_SHOFO_MULT", "1"))
STITCH_PROB = float(os.environ.get("SW4_STITCH_PROB", "0.15"))
EPOCHS = int(os.environ.get("SW4_EPOCHS", "6"))
BATCH_SIZE = int(os.environ.get("SW4_BS", "4"))
GRAD_ACCUM = int(os.environ.get("SW4_ACCUM", "4"))
LR_UNFROZEN = float(os.environ.get("SW4_LR_UNFROZEN", "1.2e-5"))
LR_ADAPTER = float(os.environ.get("SW4_LR_ADAPTER", "3.5e-5"))
LORA_RANK = int(os.environ.get("SW4_RANK", "24"))
UNFREEZE_ENC_FROM = int(os.environ.get("SW4_UNFREEZE_ENC_FROM", "8"))  # encoders.8..11
UNFREEZE_DEC_FROM = int(os.environ.get("SW4_UNFREEZE_DEC_FROM", "4"))  # decoders.4..5
CTC_WEIGHT = 0.25
ATT_WEIGHT = 0.65
PHONEME_WEIGHT = 0.10
HF_PREFIX = os.environ.get("SW4_HF_PREFIX", "exp2_unfreeze_shofo250")

WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
NEG_INF = -1e20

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


def run_training() -> None:
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))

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
            d[word] = tuple(re.sub(r"[012]$", "", p).upper() for p in parts[1:])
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

    def setup_ddp():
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
        if ws <= 1:
            return
        with torch.no_grad():
            for p in model.parameters():
                dist.broadcast(p.data, src=0)
            for b in model.buffers():
                dist.broadcast(b.data, src=0)

    def verify_ranks_identical(model: nn.Module, rank: int, ws: int, stage: str) -> None:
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
            api.create_repo(HF_V4_CKPT_REPO, repo_type="model", private=True, exist_ok=True)
            api.upload_file(
                path_or_fileobj=str(local_p),
                path_in_repo=remote_p,
                repo_id=HF_V4_CKPT_REPO,
                repo_type="model",
                commit_message=f"sw4 exp2: {remote_p}",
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

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, rank: int = 24, alpha: float = 24.0, dropout: float = 0.05):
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

    def configure_hybrid_unfreeze_and_lora(
        model: E2E,
        rank: int = 24,
        unfreeze_enc_from: int = 8,
        unfreeze_dec_from: int = 4,
    ) -> tuple[list[nn.Parameter], list[nn.Parameter], dict[str, int]]:
        """Unfreeze top Conformer/Decoder blocks full-rank; apply LoRA to lower blocks."""
        for p in model.parameters():
            p.requires_grad_(False)

        unfrozen_params: list[nn.Parameter] = []
        adapter_params: list[nn.Parameter] = []
        seen: set[int] = set()

        def _add_params(params, bucket: list[nn.Parameter]) -> int:
            added = 0
            for p in params:
                if id(p) not in seen:
                    p.requires_grad_(True)
                    bucket.append(p)
                    seen.add(id(p))
                    added += p.numel()
            return added

        # 1. Full-rank unfreezing of top Conformer encoder blocks (e.g., 8..11)
        enc_unfrozen_num = 0
        for idx, blk in enumerate(model.encoder.encoders):
            if idx >= unfreeze_enc_from:
                enc_unfrozen_num += _add_params(blk.parameters(), unfrozen_params)

        # 2. Full-rank unfreezing of top Attention decoder layers (e.g., 4..5) + output_layer
        dec_unfrozen_num = 0
        for idx, blk in enumerate(model.decoder.decoders):
            if idx >= unfreeze_dec_from:
                dec_unfrozen_num += _add_params(blk.parameters(), unfrozen_params)
        dec_unfrozen_num += _add_params(model.decoder.output_layer.parameters(), unfrozen_params)

        # 3. LoRA on lower encoder (0..unfreeze_enc_from-1) & lower decoder (0..unfreeze_dec_from-1)
        targets = ("linear_q", "linear_k", "linear_v", "linear_out", "w_1", "w_2")
        n_lora = 0
        for mn, mod in list(model.named_modules()):
            is_low_enc = False
            is_low_dec = False
            if mn.startswith("encoder.encoders."):
                parts = mn.split(".")
                if len(parts) >= 3 and parts[2].isdigit() and int(parts[2]) < unfreeze_enc_from:
                    is_low_enc = True
            elif mn.startswith("decoder.decoders."):
                parts = mn.split(".")
                if len(parts) >= 3 and parts[2].isdigit() and int(parts[2]) < unfreeze_dec_from:
                    is_low_dec = True
            if not (is_low_enc or is_low_dec):
                continue
            for cn, ch in list(mod.named_children()):
                if isinstance(ch, nn.Linear) and cn in targets:
                    wrapped = LoRALinear(ch, rank=rank, alpha=float(rank))
                    setattr(mod, cn, wrapped)
                    _add_params([wrapped.lora_a, wrapped.lora_b], adapter_params)
                    n_lora += 1

        # 4. Norms, CTC head, and warmed phoneme head go in adapter LR group
        _add_params(model.ctc.parameters(), adapter_params)
        _add_params(model.encoder.after_norm.parameters(), adapter_params)
        _add_params(model.decoder.after_norm.parameters(), adapter_params)
        if hasattr(model, "phoneme_head"):
            _add_params(model.phoneme_head.parameters(), adapter_params)

        # Always keep all BatchNorm layers strictly frozen!
        freeze_bns(model)
        unfrozen_params = [p for p in unfrozen_params if p.requires_grad]
        adapter_params = [p for p in adapter_params if p.requires_grad]
        stats = {
            "lora_modules": n_lora,
            "unfrozen_numel": sum(p.numel() for p in unfrozen_params),
            "adapter_numel": sum(p.numel() for p in adapter_params),
            "enc_unfrozen_blocks": len(model.encoder.encoders) - unfreeze_enc_from,
            "dec_unfrozen_blocks": len(model.decoder.decoders) - unfreeze_dec_from,
        }
        return unfrozen_params, adapter_params, stats

    def merge_lora(model: nn.Module) -> None:
        for _mn, parent in list(model.named_modules()):
            for cn, ch in list(parent.named_children()):
                if isinstance(ch, LoRALinear):
                    setattr(parent, cn, ch.merged_linear().to(ch.base.weight.device))

    def load_clean_base_auto_avsr(tokens: list[str]) -> E2E:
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
        return model

    def decode_hybrid_from_arrays(enc_np: np.ndarray, ctc_np: np.ndarray, dec_step_fn, tokens: list[str], eos: int) -> str:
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
            lp_np = dec_step_fn(ys, enc_np)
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

    @torch.no_grad()
    def evaluate_production_parity(model: E2E, clips, tokens: list[str], device, rank: int, ws: int, tag: str) -> dict:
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
                t_len = enc_f.size(1)
                max_steps = min(max(8, min(120, int(t_len * 0.45) + 4)), max(5, int(ctc_em * 2.2) + 3))
                min_steps = int(ctc_em * 0.45) if ctc_em >= 6 else 1
                cap_norm = max(2.0, ctc_em * 1.25)
                scorer = CTCPrefixScorer(ctc_np, eos=model.eos)
                sos = eos = model.eos
                hyps = [(0.0, 0.0, 0.0, [sos], scorer.initial_state(), None)]
                ended = []
                for step_i in range(max_steps):
                    if not hyps:
                        break
                    bsz = len(hyps)
                    ys = torch.tensor([hh[3] for hh in hyps], dtype=torch.long, device=device)
                    ym = subsequent_mask(ys.size(1), device=device).unsqueeze(0)
                    mem = enc_f.expand(bsz, -1, -1)
                    cache = (
                        None
                        if hyps[0][5] is None
                        else [
                            torch.cat([hh[5][l] for hh in hyps], dim=0)
                            for l in range(len(model.decoder.decoders))
                        ]
                    )
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                        lp, nc = model.decoder.forward_one_step(ys, ym, mem, cache=cache)
                    lp_np = lp.float().cpu().numpy()
                    nxt = []
                    for b in range(bsz):
                        _j, b_att, _b_ctc, sq, c_st, _ = hyps[b]
                        bc = [c[b : b + 1] for c in nc]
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
        idx_p = TMP_DIR / "sw4_exp2_idx.json"
        if idx_p.is_file():
            return json.loads(idx_p.read_text(encoding="utf-8"))

        train_items: list[list] = []
        pers_silent_val, pers_fw_val, pers_coding_val = [], [], []
        silent_p3_all, silent_p3_unseen, shofo_dev, sil_eval = [], [], [], []
        src_counts: Counter[str] = Counter()
        storm_train_prompts: set[tuple[str, ...]] = set()
        stitch_keys_by_tag: dict[str, set[str]] = defaultdict(set)

        # 1. Personal SFT v2
        ptar = Path(hf_hub_download(HF_PERSONAL_DATASET, "personal_sft_v2_visual.tar", repo_type="dataset", token=token))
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
                    mode_v = str(info.get("mode") or "silent")
                    skey = make_stitch_key(
                        {
                            "speaker_id": "personal_1",
                            "session_id": str(info.get("session_id") or "personal_sft_v2"),
                            "camera_id": "personal_cam0",
                            "mode": mode_v,
                        }
                    )
                    mult = 14 if info.get("is_dev_long") else 6
                    for _ in range(mult):
                        train_items.append([str(out_p), text, tgt, ptgt, skey or ""])
                    src_counts["personal_train"] += 1

        # 2. StormHacks p1 + p2 (fixed speaker-safe stitch keys + 8x weight) & Confusable-100
        utar = Path(hf_hub_download(HF_UNSEEN_DATASET, "unseen_silent_webcam.tar", repo_type="dataset", token=token))
        p3_raw_rows = []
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
                pid = str(info["prompt_id"])
                out_p = cdir / f"sw_{pid}.npy"
                np.save(out_p, arr)
                if info.get("split") == "silent_test":
                    p3_raw_rows.append([str(out_p), text])
                else:
                    storm_train_prompts.add(tuple(normalize_words(text)))
                    skey, mult, tag = build_stormhacks_entry(info)
                    if skey:
                        stitch_keys_by_tag[tag].add(skey)
                    for _ in range(mult):
                        train_items.append([str(out_p), text, tgt, ptgt, skey or ""])
                    src_counts[tag] += 1

        if stitch_keys_by_tag["stormhacks_storm_p1"] & stitch_keys_by_tag["stormhacks_storm_p2"]:
            raise RuntimeError("[SW4-EXP2] Stitch-key collision between storm_p1 and storm_p2!")

        for out_p, text in p3_raw_rows:
            silent_p3_all.append([out_p, text])
            if tuple(normalize_words(text)) not in storm_train_prompts:
                silent_p3_unseen.append([out_p, text])

        # 3. Scaled Shofo Talking Head EN (250 HD videos -> ~2,018 train + exact same 109 shofo_dev)
        shofo_train_spks: set[str] = set()
        shofo_dev_spks: set[str] = set()
        star = Path(hf_hub_download(HF_SHOFO_PILOT_DATASET, SHOFO_TAR_NAME, repo_type="dataset", token=token))
        with tarfile.open(star, "r:") as arch:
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
                pid = str(info["prompt_id"])
                out_p = cdir / f"{pid}.npy"
                np.save(out_p, arr)
                spk = str(info.get("speaker_id") or "")
                if info.get("split") == "shofo_dev":
                    shofo_dev.append([str(out_p), text])
                    shofo_dev_spks.add(spk)
                    src_counts["shofo_dev"] += 1
                else:
                    shofo_train_spks.add(spk)
                    if SHOFO_MULT > 0:
                        skey = make_stitch_key(info)
                        for _ in range(SHOFO_MULT):
                            train_items.append([str(out_p), text, tgt, ptgt, skey or ""])
                    src_counts["shofo_train"] += 1

        if shofo_train_spks & shofo_dev_spks:
            raise RuntimeError("[SW4-EXP2] Shofo speaker/video leakage between train and dev!")

        # 4. HearD silent webcam pairs (x8, allow_stitch=False)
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
                    for _ in range(8):
                        train_items.append([str(out_p), text, tgt, ptgt, ""])
                    src_counts["heard"] += 1
        except Exception as exc:  # noqa: BLE001
            print(f"[DATA] Heard warn: {exc}", flush=True)

        # 5. Anchor LRS3 shards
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
                    if info.get("lang") != "en" or info.get("fps") != 25 or not (12 <= len(arr) <= 220):
                        continue
                    tgt = encode_label(text, sp, vocab)
                    ptgt = text_to_phoneme_ids(text, cmudict)
                    if not tgt or 1 in tgt or min_ctc_frames(tgt) > len(arr):
                        continue
                    out_p = cdir / f"lrs_{s}_{first.name.split('.')[0]}.npy"
                    if not out_p.exists():
                        np.save(out_p, arr)
                    train_items.append([str(out_p), text, tgt, ptgt, ""])
                    src_counts["lrs3"] += 1

        required = {
            "personal_train": 50,
            "stormhacks_storm_p1": 50,
            "stormhacks_storm_p2": 50,
            "shofo_dev": 100,
            "shofo_train": 1500,
            "lrs3": 1000,
        }
        verify_source_counts(dict(src_counts), required)

        # 6. Static rest silence controls (20 eval clips)
        rng = np.random.default_rng(999)
        for i in range(20):
            base_frame = center_crop_88(np.load(train_items[i % len(train_items)][0], allow_pickle=False))[0]
            n_f = int(rng.integers(20, 45))
            static = np.repeat(base_frame[None, :, :], n_f, axis=0).astype(np.float32)
            static = np.clip(static + rng.normal(0.0, 1.5, static.shape), 0, 255).astype(np.uint8)
            out_p = cdir / f"sil_neg_{i:02d}.npy"
            np.save(out_p, static)
            sil_eval.append([str(out_p), ""])

        data = {
            "train": train_items,
            "source_counts": dict(src_counts),
            "pers_silent_val": pers_silent_val,
            "pers_fw_val": pers_fw_val,
            "pers_coding_val": pers_coding_val,
            "silent_p3_all": silent_p3_all,
            "silent_p3_unseen": silent_p3_unseen,
            "shofo_dev": shofo_dev,
            "sil_eval": sil_eval,
        }
        idx_p.write_text(json.dumps(data), encoding="utf-8")
        print(
            f"[DATA-SW4-EXP2] train_rows={len(train_items)} sources={dict(src_counts)} "
            f"shofo_spks={len(shofo_train_spks)}/{len(shofo_dev_spks)}",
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
        t_len, h, w = x.shape
        if random.random() < 0.50:
            x = torch.flip(x, dims=[-1])
        if random.random() < 0.45 and t_len >= 14:
            new_t = max(10, min(320, round(t_len / random.uniform(0.90, 1.25))))
            if new_t != t_len:
                x = F.interpolate(x[None, None], size=(new_t, h, w), mode="trilinear", align_corners=False)[0, 0]
                t_len = new_t
        if h > 88 and w > 88:
            sy, sx = random.randint(0, h - 88), random.randint(0, w - 88)
            x = x[:, sy : sy + 88, sx : sx + 88]
        elif h == 88 and w == 88 and random.random() < 0.45:
            x_pad = F.pad(x.unsqueeze(1), (4, 4, 4, 4), mode="replicate").squeeze(1)
            sy, sx = random.randint(0, 8), random.randint(0, 8)
            x = x_pad[:, sy : sy + 88, sx : sx + 88]
        else:
            sy, sx = (h - 88) // 2, (w - 88) // 2
            x = x[:, sy : sy + 88, sx : sx + 88]
        if random.random() < 0.45:
            x = ((x - 0.421) * random.uniform(0.84, 1.20) + 0.421 + random.uniform(-0.08, 0.08)).clamp(0.0, 1.0)
        if random.random() < 0.20 and t_len >= 20:
            w_m = random.randint(2, min(5, t_len // 6))
            s_m = random.randint(0, t_len - w_m)
            x[s_m : s_m + w_m] = 0.421
        return ((x - 0.421) / 0.165).unsqueeze(1)

    class SW4SafeStitchDataset(Dataset):
        def __init__(self, items: list[list], stitch_prob: float = 0.15):
            self.items = items
            self.stitch_prob = stitch_prob
            self.by_key: dict[str, list[int]] = defaultdict(list)
            for idx, it in enumerate(items):
                skey = str(it[4] or "")
                if skey:
                    self.by_key[skey].append(idx)

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int):
            p, _txt, tgt, ptgt, skey = self.items[idx]
            arr = center_crop_88(np.load(p, allow_pickle=False))
            tgt_out = list(tgt)
            ptgt_out = list(ptgt)

            pool = self.by_key.get(skey) if skey else None
            if pool and len(pool) > 1 and self.stitch_prob > 0 and random.random() < self.stitch_prob and len(arr) <= 150:
                j = pool[random.randrange(len(pool))]
                p2, _t2, tgt2, ptgt2, _k2 = self.items[j]
                arr2 = center_crop_88(np.load(p2, allow_pickle=False))
                if len(arr) + len(arr2) + 6 <= 300:
                    gap = np.linspace(0.0, 1.0, 4, dtype=np.float32)[:, None, None]
                    trans = ((1.0 - gap) * arr[-1].astype(np.float32) + gap * arr2[0].astype(np.float32)).astype(np.uint8)
                    arr = np.concatenate([arr, trans, arr2], axis=0)
                    tgt_out = tgt_out + list(tgt2)
                    if ptgt_out and ptgt2:
                        ptgt_out = ptgt_out + [PHONEME_TO_ID["|"]] + list(ptgt2)

            vid = augment_clip(arr)
            if min_ctc_frames(tgt_out) > vid.size(0):
                x = torch.from_numpy(arr.astype(np.float32) / 255.0)
                vid = ((x - 0.421) / 0.165).unsqueeze(1)
            if min_ctc_frames(ptgt_out) > vid.size(0):
                ptgt_out = []
            return vid, torch.tensor(tgt_out, dtype=torch.long), torch.tensor(ptgt_out, dtype=torch.long)

    def collate_sw4(batch):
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

    def find_nodes_matching(path: Path, kws: tuple[str, ...]) -> list[str]:
        m = onnx.load(str(path))
        return [
            n.name
            for n in m.graph.node
            if n.op_type in ("MatMul", "Gemm", "Conv")
            and any(k in " ".join([n.name, *n.input, *n.output]).lower() for k in kws)
        ]

    def export_and_benchmark_quant(
        model: E2E,
        tokens: list[str],
        p3_all_clips,
        p3_unseen_clips,
        out_dir: Path,
        token: str | None,
    ) -> dict:
        out_dir.mkdir(parents=True, exist_ok=True)
        cpu_m = model.eval().cpu().float()
        enc_fp32 = out_dir / "sw4_encoder_ctc.fp32.onnx"
        enc_sel = out_dir / "sw4_encoder_ctc.selective_int8.onnx"
        enc_int8 = out_dir / "sw4_encoder_ctc.int8.onnx"
        dec_fp32 = out_dir / "sw4_decoder_attn.fp32.onnx"
        dec_int8 = out_dir / "sw4_decoder_attn.int8.onnx"

        torch.onnx.export(
            EncoderCTCExport(cpu_m),
            (torch.randn(1, 1, 32, 88, 88),),
            str(enc_fp32),
            input_names=["video"],
            output_names=["enc_feat", "log_probs"],
            dynamic_axes={"video": {2: "time"}, "enc_feat": {1: "time"}, "log_probs": {0: "time"}},
            opset_version=17,
            dynamo=False,
        )
        # Variant A: Legacy QUInt8 (excludes frontend3d, ctc_lo)
        quantize_dynamic(
            str(enc_fp32),
            str(enc_int8),
            weight_type=QuantType.QUInt8,
            per_channel=True,
            nodes_to_exclude=find_nodes_matching(enc_fp32, ("ctc_lo", "frontend3d")),
        )
        # Variant B: Selective QInt8 (protects frontend3d, ctc_lo, conv_module, and top 4 Conformer blocks 8..11!)
        sel_exclude = find_nodes_matching(
            enc_fp32,
            ("ctc_lo", "frontend3d", "conv_module", "encoders.8", "encoders.9", "encoders.10", "encoders.11", "encoders/8", "encoders/9", "encoders/10", "encoders/11"),
        )
        quantize_dynamic(
            str(enc_fp32),
            str(enc_sel),
            weight_type=QuantType.QInt8,
            per_channel=True,
            nodes_to_exclude=sel_exclude,
        )

        torch.onnx.export(
            DecoderStepExport(cpu_m),
            (torch.tensor([[cpu_m.sos, 42, 100]], dtype=torch.long), torch.randn(1, 32, 768)),
            str(dec_fp32),
            input_names=["ys", "memory"],
            output_names=["log_probs"],
            dynamic_axes={"ys": {0: "batch", 1: "seq"}, "memory": {0: "batch", 1: "time"}, "log_probs": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        quantize_dynamic(
            str(dec_fp32),
            str(dec_int8),
            weight_type=QuantType.QUInt8,
            per_channel=True,
            nodes_to_exclude=find_nodes_matching(dec_fp32, ("output_layer",)),
        )

        # Full HYBRID BEAM parity benchmark on CPU across all 3 encoder variants (with int8 decoder)
        dec_sess = ort.InferenceSession(str(dec_int8), providers=["CPUExecutionProvider"])

        def dec_step_onnx(ys: np.ndarray, enc_np: np.ndarray) -> np.ndarray:
            mem = np.repeat(enc_np, len(ys), axis=0)
            return dec_sess.run(["log_probs"], {"ys": ys, "memory": mem})[0]

        unseen_refs = {ref for _, ref in p3_unseen_clips}
        parity: dict[str, Any] = {"selective_excluded_nodes": len(sel_exclude)}
        for name, ep in [("fp32_enc", enc_fp32), ("selective_qint8_enc", enc_sel), ("legacy_quint8_enc", enc_int8)]:
            esess = ort.InferenceSession(str(ep), providers=["CPUExecutionProvider"])
            t0 = time.time()
            all_e = all_w = all_ex = uns_e = uns_w = uns_ex = 0
            for crops, ref in p3_all_clips:
                vid = ((crops.astype(np.float32) / 255.0 - 0.421) / 0.165)[None, None]
                enc_np, ctc_np = esess.run(["enc_feat", "log_probs"], {"video": vid})
                hyp = decode_hybrid_from_arrays(enc_np, ctc_np, dec_step_onnx, tokens, model.eos)
                rw = normalize_words(ref)
                ed = edit_distance(rw, normalize_words(hyp))
                all_e += ed
                all_w += len(rw)
                all_ex += int(ed == 0)
                if ref in unseen_refs:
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
            print(f"[SW4-EXP2 QUANT PARITY :: {name}] {json.dumps(parity[name])}", flush=True)

        dec_fp32.unlink(missing_ok=True)
        enc_fp32.unlink(missing_ok=True)
        hf_upload(enc_sel, f"{HF_PREFIX}/best/sw4_encoder_ctc.selective_int8.onnx", token)
        hf_upload(enc_int8, f"{HF_PREFIX}/best/sw4_encoder_ctc.int8.onnx", token)
        hf_upload(dec_int8, f"{HF_PREFIX}/best/sw4_decoder_attn.int8.onnx", token)
        return parity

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
                print(f"[DATA] CMUdict fallback: {exc}", flush=True)
        hf_hub_download(BASE_MODEL_REPO, "model.safetensors")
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

    p3_all = load_eval(data["silent_p3_all"])
    p3_unseen = load_eval(data["silent_p3_unseen"])
    shofo_dev = load_eval(data["shofo_dev"])
    pers_sil = load_eval(data["pers_silent_val"])
    pers_cod = load_eval(data["pers_coding_val"])
    sil_eval = load_eval(data["sil_eval"])
    lrs3_test = load_lrs3_test()

    model = load_clean_base_auto_avsr(tokens).to(device)
    base_metrics = {
        "p3_all": evaluate_production_parity(model, p3_all, tokens, device, rank, ws, "base-p3-all"),
        "p3_unseen_wording": evaluate_production_parity(model, p3_unseen, tokens, device, rank, ws, "base-p3-unseen"),
        "shofo_dev": evaluate_production_parity(model, shofo_dev, tokens, device, rank, ws, "base-shofo-dev"),
        "pers_silent": evaluate_production_parity(model, pers_sil, tokens, device, rank, ws, "base-pers-sil"),
        "pers_coding": evaluate_production_parity(model, pers_cod, tokens, device, rank, ws, "base-pers-cod"),
        "lrs3_test": evaluate_production_parity(model, lrs3_test, tokens, device, rank, ws, "base-lrs3"),
        "silence": evaluate_production_parity(model, sil_eval, tokens, device, rank, ws, "base-sil-neg"),
    }

    ds = SW4SafeStitchDataset(data["train"], stitch_prob=STITCH_PROB)
    sampler = DistributedSampler(ds, num_replicas=ws, rank=rank, shuffle=True, seed=2026)
    loader = DataLoader(
        ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2, pin_memory=True,
        collate_fn=collate_sw4, drop_last=True,
    )
    phon_ctc_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    # PHASE 1: Warm up 41-class Phoneme CTC head ONLY (1 fast epoch, frozen encoder)
    for p in model.parameters():
        p.requires_grad_(False)
    model.phoneme_head = nn.Linear(768, len(ARPABET_PHONEMES)).to(device)
    broadcast_from_rank0(model, ws)
    verify_ranks_identical(model, rank, ws, "phase1_init")

    p_opt = torch.optim.AdamW(model.phoneme_head.parameters(), lr=1.5e-3, weight_decay=0.01)
    model.eval()
    model.phoneme_head.train()
    sampler.set_epoch(0)
    p1_losses = []
    t_p1 = time.time()
    for _step_i, (vids, lens, _tgts, ptgts, plens) in enumerate(loader, 1):
        valid_p = plens > 0
        if not bool(valid_p.any()):
            continue
        vids = vids.to(device, non_blocking=True)
        lens = lens.to(device, non_blocking=True)
        ptgts = ptgts.to(device, non_blocking=True)
        plens = plens.to(device, non_blocking=True)
        pm = make_non_pad_mask(lens).to(device).unsqueeze(-2)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            enc, _ = model.encoder(model.proj_encoder(model.frontend(vids)), pm)
        p_logits = model.phoneme_head(enc.float())
        p_lp = F.log_softmax(p_logits[valid_p], dim=-1).transpose(0, 1)
        l_phon = phon_ctc_fn(p_lp, ptgts[valid_p], lens[valid_p], plens[valid_p])
        if torch.isfinite(l_phon):
            p_opt.zero_grad(set_to_none=True)
            l_phon.backward()
            if ws > 1:
                for p in model.phoneme_head.parameters():
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            torch.nn.utils.clip_grad_norm_(model.phoneme_head.parameters(), 2.0)
            p_opt.step()
            p1_losses.append(float(l_phon.item()))
    if rank == 0:
        print(
            f"[PHASE 1 DONE] phoneme_head warmup loss={np.mean(p1_losses):.3f} "
            f"(tail={np.mean(p1_losses[-50:]):.3f}) in {(time.time() - t_p1) / 60:.2f}m",
            flush=True,
        )

    # PHASE 2: Hybrid Unfreeze (encoders.8..11 + decoders.4..5 + output_layer) + LoRA (0..7)
    unfrozen_params, adapter_params, param_stats = configure_hybrid_unfreeze_and_lora(
        model,
        rank=LORA_RANK,
        unfreeze_enc_from=UNFREEZE_ENC_FROM,
        unfreeze_dec_from=UNFREEZE_DEC_FROM,
    )
    model = model.to(device)
    broadcast_from_rank0(model, ws)
    verify_ranks_identical(model, rank, ws, "phase2_init")
    if rank == 0:
        print(
            f"[SW4-EXP2] Phase 2: {json.dumps(param_stats)} | "
            f"lr_unfrozen={LR_UNFROZEN} lr_adapter={LR_ADAPTER} epochs={EPOCHS}",
            flush=True,
        )

    train_params = unfrozen_params + adapter_params
    optimizer = torch.optim.AdamW(
        [
            {"params": unfrozen_params, "lr": LR_UNFROZEN, "weight_decay": 0.02},
            {"params": adapter_params, "lr": LR_ADAPTER, "weight_decay": 0.01},
        ]
    )
    total_opt_steps = max(1, (len(loader) // GRAD_ACCUM) * EPOCHS)
    warmup_steps = max(10, int(0.05 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_score = 999.0
    lrs3_ceiling = base_metrics["lrs3_test"]["hybrid_wer"] + 1.5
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

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                with torch.no_grad():
                    feat = model.proj_encoder(model.frontend(vids))
                enc, _ = model.encoder(feat, pm)
                yi, yo = add_sos_eos(tgts, model.sos, model.eos, model.ignore_id)
                pred, _ = model.decoder(yi, target_mask(yi, model.ignore_id), enc, pm)
                phon_logits = model.phoneme_head(enc)

            l_ctc, _ = model.ctc(enc.float(), lens, tgts)
            l_att = model.criterion(pred.float(), yo)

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
                    torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    if not verified_step1:
                        verify_ranks_identical(model, rank, ws, "phase2_after_step_1")
                        verified_step1 = True
                optimizer.zero_grad(set_to_none=True)
                had_bad = False

        ep_m = {
            "epoch": ep,
            "train_loss": round(float(np.mean(ep_losses)), 4) if ep_losses else 0.0,
            "min": round((time.time() - t0) / 60.0, 2),
            "p3_all": evaluate_production_parity(model, p3_all, tokens, device, rank, ws, f"ep{ep}-p3-all"),
            "p3_unseen_wording": evaluate_production_parity(model, p3_unseen, tokens, device, rank, ws, f"ep{ep}-p3-unseen"),
            "shofo_dev": evaluate_production_parity(model, shofo_dev, tokens, device, rank, ws, f"ep{ep}-shofo-dev"),
            "pers_silent": evaluate_production_parity(model, pers_sil, tokens, device, rank, ws, f"ep{ep}-pers-sil"),
            "pers_coding": evaluate_production_parity(model, pers_cod, tokens, device, rank, ws, f"ep{ep}-pers-cod"),
            "lrs3_test": evaluate_production_parity(model, lrs3_test, tokens, device, rank, ws, f"ep{ep}-lrs3"),
            "silence": evaluate_production_parity(model, sil_eval, tokens, device, rank, ws, f"ep{ep}-sil-neg"),
        }
        if rank == 0:
            history.append(ep_m)
            mf = WORK_DIR / "train_metrics.json"
            mf.write_text(
                json.dumps(
                    {
                        "source_counts": data["source_counts"],
                        "param_stats": param_stats,
                        "config": {
                            "shofo_tar": SHOFO_TAR_NAME,
                            "shofo_mult": SHOFO_MULT,
                            "stitch_prob": STITCH_PROB,
                            "epochs": EPOCHS,
                            "rank": LORA_RANK,
                            "unfreeze_enc_from": UNFREEZE_ENC_FROM,
                            "unfreeze_dec_from": UNFREEZE_DEC_FROM,
                            "lr_unfrozen": LR_UNFROZEN,
                            "lr_adapter": LR_ADAPTER,
                        },
                        "baseline": base_metrics,
                        "history": history,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            hf_upload(mf, f"{HF_PREFIX}/train_metrics.json", token)

            comp = (
                0.45 * ep_m["p3_unseen_wording"]["hybrid_wer"]
                + 0.35 * ep_m["shofo_dev"]["hybrid_wer"]
                + 0.20 * ep_m["pers_silent"]["hybrid_wer"]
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
                    f"[SW4-EXP2] NEW BEST comp={best_score:.2f}% | "
                    f"p3_unseen={ep_m['p3_unseen_wording']['hybrid_wer']:.2f}% "
                    f"p3_all={ep_m['p3_all']['hybrid_wer']:.2f}% (ex={ep_m['p3_all']['hybrid_exact']}) | "
                    f"shofo_dev={ep_m['shofo_dev']['hybrid_wer']:.2f}% | "
                    f"pers_sil={ep_m['pers_silent']['hybrid_wer']:.2f}% lrs3={ep_m['lrs3_test']['hybrid_wer']:.2f}%",
                    flush=True,
                )
        barrier(ws)

    if rank == 0:
        bp = WORK_DIR / "best_trainable.pt"
        if bp.exists():
            model.load_state_dict(torch.load(bp, map_location=device, weights_only=False), strict=False)
            merge_lora(model)
            onnx_res = export_and_benchmark_quant(
                model, tokens, p3_all, p3_unseen, WORK_DIR / "onnx_best", token
            )
            (WORK_DIR / "onnx_parity.json").write_text(json.dumps(onnx_res, indent=2), encoding="utf-8")
            hf_upload(WORK_DIR / "onnx_parity.json", f"{HF_PREFIX}/onnx_parity.json", token)
            print("[SW4-EXP2] ALL DONE! Private experimental ONNX + selective quant parity uploaded.", flush=True)

    barrier(ws)
    if ws > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    if "SW4_BOOT" not in os.environ:
        bootstrap()
        os.environ["SW4_BOOT"] = "1"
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
    run_training()
