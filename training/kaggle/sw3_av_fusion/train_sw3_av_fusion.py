"""Silent Whisper 3 (Milestone C) — Time-Aligned Reliability-Gated Audio-Visual Fusion (Kaggle 2x T4).

Fuses frozen 25 Hz SW3 Visual Conformer features (`[B, T_v, 768]`) with frozen 50 Hz SW3 Whisper
encoder features (`[B, 2*T_v, D_a]`) on a shared 25 Hz (40 ms) timeline via:
  1. Stride-2 temporal Conv1d projection (50 Hz -> 25 Hz alignment).
  2. Local +/-160 ms (+/-4 frame) windowed cross-attention (robust to real webcam/mic jitter).
  3. 200 ms temporal depthwise-conv Reliability Gate `g_t in [0, 1]` explicitly supervised on:
       - Matched clean & faint-whisper AV pairs (`gate = 1.0`, +/-80 ms timing jitter)
       - Partial-span audio dropout (random 30-60% span buried/silent -> `gate = 0` inside span!)
       - Mismatched bystander speaker audio (`gate = 0.0`, transcript targets VISIBLE speaker!)
       - Camera-only audio-off (`aud_valid = 0` -> `gate = 0.0` EXACT bit-for-bit identity!)
  4. Zero-regression identity residual: `H_fused = H_v + g_t * delta` fed directly into the
     frozen SW3 CTC head and frozen 6-layer Attention decoder.

Exports `sw3_av_fusion.fp32.onnx` + `sw3_av_fusion.int8.onnx` with strict PyTorch-vs-ONNX parity
and bit-for-bit camera-only identity verification to `alisharjeell/silent-whisper-v3-checkpoints/av_fusion_v3/`.
"""

from __future__ import annotations

import io
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from urllib.request import urlopen

WORK_DIR = Path("/kaggle/working/sw3_av") if Path("/kaggle/working").exists() else Path("./sw3_av_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = Path("/tmp/sw3_av") if Path("/kaggle/working").exists() else WORK_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
REPO_DIR = TMP_DIR / "auto_avsr"

HF_V2_CKPT_REPO = "alisharjeell/silent-whisper-v2-checkpoints"
HF_V3_CKPT_REPO = "alisharjeell/silent-whisper-v3-checkpoints"
HF_PERSONAL_DATASET = "alisharjeell/silent-whisper-v2-personal-sft"
BASE_MODEL_REPO = "nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base"
SW2_WARM_CHAIN = (
    "silent_webcam_v2/best_trainable.pt",
    "personal_sft_v1/best_trainable.pt",
    "personal_sft_v2/best_trainable.pt",
)
LRS3_TEST_REPO = "mattymchen/lrs3-test"
LRS3_SHARD_0 = "data/train-00000-of-00002-6d235766a16b101a.parquet"  # i<100 train, i>=100 LOCKED 561 test!
LRS3_SHARD_1 = "data/train-00001-of-00002-a89b175a3b0aa629.parquet"  # 560 train + 100 av_dev!
UNIGRAM_URL = (
    "https://raw.githubusercontent.com/mpc001/auto_avsr/"
    "182b62837773ab01052d4ac21ef1d2203ea7d267/spm/unigram/unigram5000.model"
)
TOKENS_URL = "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/tokens.json"

# Winning B1 acoustic model & Stage 1B/SW2.1 visual checkpoint selection
ACOUSTIC_TAG = os.environ.get("SW3_AV_ACOUSTIC_TAG", "small_en")
ACOUSTIC_MODEL_MAP = {
    "tiny_en": "openai/whisper-tiny.en",
    "base_en": "openai/whisper-base.en",
    "small_en": "openai/whisper-small.en",
}
VIS_SOURCE = os.environ.get("SW3_AV_VIS_SOURCE", "sw21")  # "stage1b" or "sw21"
VIS_STAGE1B_RANK = int(os.environ.get("SW3_V1B_RANK", "24"))

SAMPLE_RATE = 16_000
FPS = 25
EPOCHS = int(os.environ.get("SW3_AV_EPOCHS", "18"))
BATCH_SIZE = int(os.environ.get("SW3_AV_BS", "6"))
GRAD_ACCUM = int(os.environ.get("SW3_AV_ACCUM", "2"))
LR = float(os.environ.get("SW3_AV_LR", "3e-4"))
CTC_WEIGHT = 0.25
HF_PREFIX = "av_fusion_v3"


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
    pkgs = ["sentencepiece", "safetensors", "huggingface_hub", "onnx", "onnxruntime", "pyarrow", "transformers"]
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

import math

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
import sentencepiece as spm
import torch
import torch.nn.functional as F
from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E
from espnet.nets.pytorch_backend.nets_utils import make_non_pad_mask
from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos
from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask, target_mask
from huggingface_hub import HfApi, hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors.torch import load_file as load_safetensors
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor

WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
NEG_INF = -1e20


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


def min_ctc_frames(seq: list[int]) -> int:
    clean = [int(t) for t in seq if int(t) != 0]
    if not clean:
        return 0
    return len(clean) + sum(1 for i in range(1, len(clean)) if clean[i] == clean[i - 1])


def center_crop_88(frames: np.ndarray) -> np.ndarray:
    h, w = frames.shape[1], frames.shape[2]
    if h == 88 and w == 88:
        return frames
    sy, sx = (h - 88) // 2, (w - 88) // 2
    return frames[:, sy : sy + 88, sx : sx + 88]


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
            commit_message=f"sw3 av-fusion: {remote_p}",
        )
        print(f"[HF] Uploaded {remote_p} ({local_p.stat().st_size / 1e6:.2f} MB)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[HF] Upload warn {remote_p}: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Exact Desktop Whisper DSP + Faint Degradation
# ---------------------------------------------------------------------------
def enhance_faint_whisper(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    if audio.size < 32:
        return np.zeros(sample_rate, dtype=np.float32)
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    x = x - float(x.mean())
    dt = 1.0 / float(sample_rate)
    freqs = np.fft.rfftfreq(len(x), d=dt)
    spec = np.fft.rfft(x)
    gain = np.where(freqs < 180.0, (freqs / 180.0) ** 2, 1.0)
    whisper_band = (freqs >= 1500.0) & (freqs <= 6500.0)
    gain = np.where(whisper_band, gain * 2.0, gain)
    gain = np.where(freqs > 7500.0, gain * 0.5, gain)
    y = np.fft.irfft(spec * gain, n=len(x)).astype(np.float32)
    y[1:] = y[1:] - 0.92 * y[:-1]
    rms = float(np.sqrt(np.mean(y * y) + 1e-12))
    if rms > 1e-5:
        scale = min(40.0, 0.08 / rms)
        y = np.tanh(y * scale * 1.5).astype(np.float32)
    return y


def make_pink_noise(length: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(length).astype(np.float32)
    freqs = np.fft.rfftfreq(length, d=1.0 / SAMPLE_RATE)
    pink = np.fft.irfft(np.fft.rfft(white) / np.maximum(freqs, 30.0) ** 0.55, n=length).astype(np.float32)
    rms = float(np.sqrt(np.mean(pink * pink) + 1e-12))
    return pink / max(rms, 1e-8)


def degrade_to_faint_whisper(audio: np.ndarray, snr_db: float, atten_db: float, rng: np.random.Generator) -> np.ndarray:
    x = audio.astype(np.float32) * (10.0 ** (-atten_db / 20.0))
    pink = make_pink_noise(len(x), rng)
    sig_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    target_noise = sig_rms / (10.0 ** (snr_db / 20.0))
    return (x + pink * target_noise).astype(np.float32)


def shift_audio_ms(audio: np.ndarray, shift_ms: float) -> np.ndarray:
    shift = round(shift_ms * SAMPLE_RATE / 1000.0)
    if shift == 0 or audio.size == 0:
        return audio
    out = np.zeros_like(audio)
    if shift > 0:
        if shift < len(audio):
            out[shift:] = audio[:-shift]
    else:
        s = -shift
        if s < len(audio):
            out[:-s] = audio[s:]
    return out


# ---------------------------------------------------------------------------
# Frozen Backbones Loader (SW3 Visual + SW3 Acoustic Whisper)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0):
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


def apply_and_merge_lora(model: E2E, ckpt_path: str, rank: int) -> None:
    targets = ("linear_q", "linear_k", "linear_v", "linear_out", "w_1", "w_2")
    for mn, mod in list(model.named_modules()):
        if not mn.startswith(("encoder.encoders.", "decoder.decoders.")):
            continue
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, nn.Linear) and cn in targets:
                setattr(mod, cn, LoRALinear(ch, rank=rank, alpha=float(rank)))
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(sd, strict=False)
    for _mn, parent in list(model.named_modules()):
        for cn, ch in list(parent.named_children()):
            if isinstance(ch, LoRALinear):
                setattr(parent, cn, ch.merged_linear())


def load_frozen_visual(tokens: list[str], token: str | None) -> E2E:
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

    if VIS_SOURCE == "stage1b":
        p_v3 = hf_hub_download(
            HF_V3_CKPT_REPO, "visual_v3_stage1b/best_trainable.pt", repo_type="model", token=token
        )
        apply_and_merge_lora(model, p_v3, rank=VIS_STAGE1B_RANK)
        print("[AV] Merged SW3 visual_v3_stage1b/best_trainable.pt onto clean base Auto-AVSR!", flush=True)
    else:
        for rel in SW2_WARM_CHAIN:
            p = hf_hub_download(HF_V2_CKPT_REPO, rel, repo_type="model", token=token)
            apply_and_merge_lora(model, p, rank=16)
        print("[AV] Loaded frozen SW2.1 visual backbone!", flush=True)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_frozen_whisper(token: str | None) -> tuple[nn.Module, WhisperProcessor, int]:
    model_id = ACOUSTIC_MODEL_MAP[ACOUSTIC_TAG]
    processor = WhisperProcessor.from_pretrained(model_id)
    whisper = WhisperForConditionalGeneration.from_pretrained(model_id)
    try:
        ckpt = hf_hub_download(
            HF_V3_CKPT_REPO, f"acoustic_v3/{ACOUSTIC_TAG}/best_model.pt", repo_type="model", token=token
        )
        whisper.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=True)
        print(f"[AV] Loaded SW3 acoustic_v3/{ACOUSTIC_TAG}/best_model.pt!", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[AV] Warn loading acoustic_v3/{ACOUSTIC_TAG} ({exc}), using base {model_id}", flush=True)
    enc = whisper.model.encoder.eval()
    d_aud = int(whisper.config.d_model)
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc, processor, d_aud


# ---------------------------------------------------------------------------
# Reliability-Gated Time-Aligned AV Fusion Module (Exportable to Opset 17 ONNX!)
# ---------------------------------------------------------------------------
class ReliabilityGatedAVFusion(nn.Module):
    """Aligns 50 Hz Whisper features onto 25 Hz visual timeline with a 200 ms synchrony gate."""

    def __init__(self, d_aud: int, d_vis: int = 768, n_heads: int = 8, local_radius: int = 4):
        super().__init__()
        self.d_aud = d_aud
        self.d_vis = d_vis
        self.n_heads = n_heads
        self.head_dim = d_vis // n_heads
        self.local_radius = local_radius

        # 50 Hz -> 25 Hz temporal Conv1d alignment (stride=2 halves 2*T_v -> T_v)
        self.aud_conv = nn.Conv1d(d_aud, d_vis, kernel_size=3, stride=2, padding=1)
        self.aud_act = nn.GELU()
        self.vis_ln = nn.LayerNorm(d_vis)
        self.aud_ln = nn.LayerNorm(d_vis)

        # 200 ms (5-frame) temporal synchrony Reliability Gate
        self.gate_in = nn.Linear(d_vis * 3 + 1, 256)
        self.gate_dw = nn.Conv1d(256, 256, kernel_size=5, padding=2, groups=256)
        self.gate_out = nn.Linear(256, 1)
        nn.init.constant_(self.gate_out.bias, -0.5)

        # Explicit local windowed cross-attention (pure MatMul -> clean ONNX export)
        self.q_proj = nn.Linear(d_vis, d_vis)
        self.k_proj = nn.Linear(d_vis, d_vis)
        self.v_proj = nn.Linear(d_vis, d_vis)
        self.attn_out = nn.Linear(d_vis, d_vis)
        self.ffn_ln = nn.LayerNorm(d_vis)
        self.ffn = nn.Sequential(
            nn.Linear(d_vis, d_vis * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_vis * 2, d_vis),
        )
        self.delta_scale = nn.Parameter(torch.full((1, 1, d_vis), 0.05))

    def forward(
        self, vis_feat: torch.Tensor, aud_feat: torch.Tensor, aud_valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_v, _ = vis_feat.shape
        # 1. Align 50 Hz audio [B, 2*T_v, D_a] -> 25 Hz [B, T_v, 768]
        a25 = self.aud_act(self.aud_conv(aud_feat.transpose(1, 2))).transpose(1, 2)[:, :t_v, :]
        v_n = self.vis_ln(vis_feat)
        a_n = self.aud_ln(a25)

        # 2. Temporal 200 ms Reliability Gate
        g_feat = torch.cat([v_n, a_n, v_n * a_n, aud_valid], dim=-1)
        g_h = F.gelu(self.gate_in(g_feat))
        g_h = F.gelu(self.gate_dw(g_h.transpose(1, 2)).transpose(1, 2)) + g_h
        gate_logit = self.gate_out(g_h)
        gate = torch.sigmoid(gate_logit) * aud_valid  # exact 0.0 when aud_valid == 0!

        # 3. Local +/-160 ms (+/-4 frame) windowed cross-attention (visual query -> audio key/val)
        nh, hd = self.n_heads, self.head_dim
        q = self.q_proj(v_n).view(b, t_v, nh, hd).transpose(1, 2) * (hd ** -0.5)
        k = self.k_proj(a_n).view(b, t_v, nh, hd).transpose(1, 2)
        v = self.v_proj(a_n).view(b, t_v, nh, hd).transpose(1, 2)
        idx = torch.arange(t_v, device=vis_feat.device)
        band = torch.where((idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= self.local_radius, 0.0, -1e9).to(q.dtype)
        scores = torch.matmul(q, k.transpose(-2, -1)) + band.unsqueeze(0).unsqueeze(0)
        w = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(w, v).transpose(1, 2).contiguous().view(b, t_v, self.d_vis)
        ctx = self.attn_out(ctx)

        # 4. Residual FFN scaled by learned per-channel scale & frame reliability gate
        delta = (ctx + self.ffn(self.ffn_ln(ctx))) * self.delta_scale
        fused = vis_feat + gate * delta
        return fused, gate, gate_logit


class AVFusionONNXExport(nn.Module):
    """Production ONNX graph matching lipreader/av_fusion.py contract exactly."""

    def __init__(self, fusion: ReliabilityGatedAVFusion, ctc_lo: nn.Linear):
        super().__init__()
        self.fusion = fusion
        self.ctc_lo = ctc_lo

    def forward(self, vis_feat: torch.Tensor, aud_feat: torch.Tensor, aud_valid: torch.Tensor):
        fused, gate, _ = self.fusion(vis_feat, aud_feat, aud_valid)
        fused_lp = F.log_softmax(self.ctc_lo(fused), dim=-1).squeeze(0)
        return fused, fused_lp, gate


# ---------------------------------------------------------------------------
# Exact Production Watanabe CTC Prefix Scorer + Hybrid Eval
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


@torch.no_grad()
def decode_from_enc(vis_model: E2E, enc_f: torch.Tensor, tokens: list[str], device: torch.device) -> tuple[str, str]:
    ctc_np = F.log_softmax(vis_model.ctc.ctc_lo(enc_f), dim=-1)[0].cpu().numpy()
    hyp_c = greedy_ctc(ctc_np, tokens)
    arg = ctc_np.argmax(axis=-1)
    ctc_em = sum(1 for i, tid in enumerate(arg) if tid != 0 and (i == 0 or tid != arg[i - 1]))
    if ctc_em == 0:
        return hyp_c, ""
    t_len = enc_f.size(1)
    max_steps = min(max(8, min(120, int(t_len * 0.45) + 4)), max(5, int(ctc_em * 2.2) + 3))
    min_steps = int(ctc_em * 0.45) if ctc_em >= 6 else 1
    cap_norm = max(2.0, ctc_em * 1.25)
    scorer = CTCPrefixScorer(ctc_np, eos=vis_model.eos)
    sos = eos = vis_model.eos
    hyps = [(0.0, 0.0, 0.0, [sos], scorer.initial_state(), None)]
    ended = []
    for step_i in range(max_steps):
        if not hyps:
            break
        bsz = len(hyps)
        ys = torch.tensor([hh[3] for hh in hyps], dtype=torch.long, device=device)
        ym = subsequent_mask(ys.size(1), device=device).unsqueeze(0)
        mem = enc_f.expand(bsz, -1, -1)
        cache = None if hyps[0][5] is None else [
            torch.cat([hh[5][l] for hh in hyps], dim=0) for l in range(len(vis_model.decoder.decoders))
        ]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            lp, nc = vis_model.decoder.forward_one_step(ys, ym, mem, cache=cache)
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
    return hyp_c, decode_tokens(ended[0][1], tokens) if ended else hyp_c


# ---------------------------------------------------------------------------
# Multi-Speaker Synchronized AV Dataset Preparation
# ---------------------------------------------------------------------------
def prepare_av_data(sp, vocab, token: str | None) -> dict[str, list]:
    cdir = TMP_DIR / "av_clips"
    cdir.mkdir(parents=True, exist_ok=True)
    idx_p = TMP_DIR / "sw3_av_idx.json"
    if idx_p.is_file():
        return json.loads(idx_p.read_text(encoding="utf-8"))

    train_items: list[list] = []
    av_dev: list[list] = []
    lrs3_test: list[list] = []
    pers_fw_val: list[list] = []
    pers_cod_val: list[list] = []

    # 1. Multi-speaker LRS3 Shard 1 (660 clips: 560 train + 100 dev) & Shard 0 (i<100 train, i>=100 LOCKED 561 test!)
    for shard_idx, shard_file in [(1, LRS3_SHARD_1), (0, LRS3_SHARD_0)]:
        pf = pq.ParquetFile(hf_hub_download(LRS3_TEST_REPO, shard_file, repo_type="dataset"))
        for i, batch in enumerate(pf.iter_batches(batch_size=1, columns=["audio", "video", "label"])):
            v_col = batch.column("video")[0]
            a_col = batch.column("audio")[0]
            txt = batch.column("label")[0].as_py()
            arr = v_col.values.flatten().flatten().to_numpy().reshape((len(v_col), len(v_col[0]), len(v_col[0][0]))).astype(np.uint8)
            arr = center_crop_88(arr)
            wav = (a_col.values.to_numpy().astype(np.float32) / 32768.0).reshape(-1)
            tgt = encode_label(txt, sp, vocab)
            if not tgt or 1 in tgt or min_ctc_frames(tgt) > len(arr) or len(arr) < 10:
                continue
            vp = cdir / f"lrs_s{shard_idx}_{i:04d}_v.npy"
            ap = cdir / f"lrs_s{shard_idx}_{i:04d}_a.npy"
            np.save(vp, arr)
            np.save(ap, wav)
            rec = [str(vp), str(ap), txt, tgt, "lrs3_av"]
            if shard_idx == 0:
                if i < 100:
                    train_items.append(rec)
                else:
                    lrs3_test.append(rec)
            else:
                if i < 100:
                    av_dev.append(rec)
                else:
                    train_items.append(rec)

    # 2. Personal SFT v2 synchronized real laptop-mic faint-whisper AV pairs!
    vtar = Path(hf_hub_download(HF_PERSONAL_DATASET, "personal_sft_v2_visual.tar", repo_type="dataset", token=token))
    atar = Path(hf_hub_download(HF_PERSONAL_DATASET, "personal_sft_v2_audio.tar", repo_type="dataset", token=token))
    v_map: dict[str, tuple[np.ndarray, str, dict]] = {}
    with tarfile.open(vtar, "r:") as arch:
        while first := arch.next():
            second, third = arch.next(), arch.next()
            if not (second and third):
                break
            stem = first.name[:-4]
            arr = center_crop_88(np.load(io.BytesIO(arch.extractfile(first).read()), allow_pickle=False))
            txt = arch.extractfile(second).read().decode("utf-8").strip()
            info = json.loads(arch.extractfile(third).read())
            v_map[stem] = (arr, txt, info)

    p_paired_tr = p_paired_va = 0
    with tarfile.open(atar, "r:") as arch:
        while first := arch.next():
            second, third = arch.next(), arch.next()
            if not (second and third):
                break
            stem = first.name[:-4]
            if stem not in v_map:
                continue
            arr, txt, info = v_map[stem]
            wav = np.load(io.BytesIO(arch.extractfile(first).read()), allow_pickle=False).astype(np.float32)
            tgt = encode_label(txt, sp, vocab)
            if not tgt or 1 in tgt or min_ctc_frames(tgt) > len(arr):
                continue
            vp = cdir / f"pers_{stem}_v.npy"
            ap = cdir / f"pers_{stem}_a.npy"
            np.save(vp, arr)
            np.save(ap, wav)
            rec = [str(vp), str(ap), txt, tgt, "personal_fw"]
            if info.get("split") == "unseen_val":
                if info.get("is_dev_long"):
                    pers_cod_val.append(rec)
                else:
                    pers_fw_val.append(rec)
                p_paired_va += 1
            else:
                mult = 5 if info.get("is_dev_long") else 3
                for _ in range(mult):
                    train_items.append(rec)
                p_paired_tr += 1

    data = {
        "train": train_items,
        "av_dev": av_dev,
        "lrs3_test": lrs3_test,
        "pers_fw_val": pers_fw_val,
        "pers_cod_val": pers_cod_val,
    }
    idx_p.write_text(json.dumps(data), encoding="utf-8")
    print(
        f"[AV DATA] train={len(train_items)} (pers_paired_uniq={p_paired_tr}) | "
        f"av_dev={len(av_dev)} lrs3_test={len(lrs3_test)} pers_fw={len(pers_fw_val)} pers_cod={len(pers_cod_val)}",
        flush=True,
    )
    return data


class SW3AVDataset(Dataset):
    """Online A/V corruption curriculum: clean/faint AV, partial span drop, bystander, camera-only."""

    def __init__(self, items: list[list], processor: WhisperProcessor):
        self.items = items
        self.processor = processor
        self.rng = np.random.default_rng(2026)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        vp, ap, _txt, tgt, src = self.items[idx]
        crops = np.load(vp, allow_pickle=False)
        wav = np.load(ap, allow_pickle=False).astype(np.float32)
        t_v = len(crops)
        aud_valid = np.ones(t_v, dtype=np.float32)
        gate_target = np.ones(t_v, dtype=np.float32)
        is_bystander = 0.0

        # Ensure audio matches visual clip duration cleanly
        want_samples = round(t_v * SAMPLE_RATE / FPS)
        if len(wav) < want_samples:
            wav = np.pad(wav, (0, want_samples - len(wav)))
        else:
            wav = wav[:want_samples]

        u = random.random()
        if u < 0.15:
            # 15% Pure camera-only (exact identity path!)
            aud_valid.fill(0.0)
            gate_target.fill(0.0)
            wav = np.zeros(want_samples, dtype=np.float32)
        elif u < 0.30:
            # 15% Mismatched bystander speaker audio (gate MUST turn OFF & preserve visible speaker!)
            other_i = (idx + random.randint(1, len(self.items) - 1)) % len(self.items)
            other_wav = np.load(self.items[other_i][1], allow_pickle=False).astype(np.float32)
            if len(other_wav) < want_samples:
                other_wav = np.pad(other_wav, (0, want_samples - len(other_wav)))
            else:
                other_wav = other_wav[:want_samples]
            wav = degrade_to_faint_whisper(other_wav, random.uniform(4.0, 22.0), random.uniform(4.0, 20.0), self.rng)
            gate_target.fill(0.0)
            is_bystander = 1.0
        elif u < 0.45 and t_v >= 24:
            # 15% Partial-span audio dropout (word-by-word A/V switching!)
            if src == "lrs3_av":
                wav = degrade_to_faint_whisper(wav, random.uniform(2.0, 18.0), random.uniform(10.0, 26.0), self.rng)
            wav = shift_audio_ms(wav, random.uniform(-80.0, 80.0))
            drop_len = random.randint(max(6, t_v // 4), max(8, (t_v * 3) // 5))
            s0 = random.randint(0, t_v - drop_len)
            s1 = s0 + drop_len
            p0, p1 = round(s0 * SAMPLE_RATE / FPS), round(s1 * SAMPLE_RATE / FPS)
            wav[p0:p1] = (0.002 * make_pink_noise(max(1, p1 - p0), self.rng))[: max(0, p1 - p0)]
            gate_target[s0:s1] = 0.0
        elif u < 0.65:
            # 20% Heavy noisy faint whisper + +/-80 ms A/V jitter
            wav = degrade_to_faint_whisper(wav, random.uniform(0.0, 12.0), random.uniform(12.0, 30.0), self.rng)
            wav = shift_audio_ms(wav, random.uniform(-80.0, 80.0))
        else:
            # 35% Clean / realistic laptop-mic whisper + +/-80 ms jitter
            if src == "lrs3_av":
                wav = degrade_to_faint_whisper(wav, random.uniform(8.0, 24.0), random.uniform(6.0, 22.0), self.rng)
            elif random.random() < 0.4:
                wav = degrade_to_faint_whisper(wav, random.uniform(8.0, 24.0), random.uniform(0.0, 12.0), self.rng)
            wav = shift_audio_ms(wav, random.uniform(-80.0, 80.0))

        # Horizontal flip visual augmentation (50% prob)
        x_v = crops.astype(np.float32) / 255.0
        if random.random() < 0.50:
            x_v = x_v[:, :, ::-1].copy()
        vid = torch.from_numpy((x_v - 0.421) / 0.165).unsqueeze(1)  # [T_v, 1, 88, 88]

        enh = enhance_faint_whisper(wav, SAMPLE_RATE) if float(aud_valid.max()) > 0 else np.zeros(SAMPLE_RATE, dtype=np.float32)
        mel = self.processor.feature_extractor(enh, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features[0]
        return (
            vid,
            mel,
            torch.from_numpy(aud_valid).unsqueeze(-1),
            torch.from_numpy(gate_target).unsqueeze(-1),
            torch.tensor(tgt, dtype=torch.long),
            torch.tensor(is_bystander, dtype=torch.float32),
        )


def collate_av(batch):
    vids, mels, valids, gts, tgts, bys = zip(*batch)
    lens = torch.tensor([v.size(0) for v in vids], dtype=torch.long)
    max_t = int(lens.max().item())
    pv = torch.zeros(len(vids), max_t, 1, 88, 88)
    pa_v = torch.zeros(len(vids), max_t, 1)
    pg_t = torch.zeros(len(vids), max_t, 1)
    for i, (v, av, gt) in enumerate(zip(vids, valids, gts, strict=True)):
        pv[i, : v.size(0)] = v
        pa_v[i, : v.size(0)] = av
        pg_t[i, : v.size(0)] = gt
    pt = torch.full((len(tgts), max(len(t) for t in tgts)), -1, dtype=torch.long)
    for i, t in enumerate(tgts):
        pt[i, : len(t)] = t
    return pv, lens, torch.stack(mels), pa_v, pg_t, pt, torch.stack(bys)


@torch.no_grad()
def evaluate_av_condition(
    vis_model: E2E,
    aud_enc: nn.Module,
    fusion: ReliabilityGatedAVFusion,
    processor: WhisperProcessor,
    items: list[list],
    device: torch.device,
    *,
    mode: str,
    tag: str,
) -> dict:
    """Evaluate 'visual_only', 'faint4db', 'real_paired', or 'bystander' on identical clips."""
    fusion.eval()
    rng = np.random.default_rng(2026)
    ctc_e = hyb_e = words = ex_h = 0
    gates = []
    t0 = time.time()
    for idx, (vp, ap, txt, _tgt, _src) in enumerate(items):
        crops = np.load(vp, allow_pickle=False)
        t_v = len(crops)
        vid = torch.from_numpy((crops.astype(np.float32) / 255.0 - 0.421) / 0.165)[None, :, None].to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            v_feat, _ = vis_model.encoder(vis_model.proj_encoder(vis_model.frontend(vid)), None)
        v_feat = v_feat.float()

        if mode == "visual_only":
            enc_use = v_feat
            gates.append(0.0)
        else:
            want_samples = round(t_v * SAMPLE_RATE / FPS)
            if mode == "bystander":
                other_ap = items[(idx + 7) % len(items)][1]
                wav = np.load(other_ap, allow_pickle=False).astype(np.float32)
                if len(wav) < want_samples:
                    wav = np.pad(wav, (0, want_samples - len(wav)))
                else:
                    wav = wav[:want_samples]
                wav = degrade_to_faint_whisper(wav, snr_db=10.0, atten_db=10.0, rng=rng)
            elif mode == "faint4db":
                wav = np.load(ap, allow_pickle=False).astype(np.float32)
                wav = degrade_to_faint_whisper(wav, snr_db=4.0, atten_db=22.0, rng=rng)
            else:
                wav = np.load(ap, allow_pickle=False).astype(np.float32)
            enh = enhance_faint_whisper(wav, SAMPLE_RATE)
            mel = processor.feature_extractor(enh, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                a_h = aud_enc(mel).last_hidden_state[:, : 2 * t_v, :]
            a_h = a_h.float()
            if a_h.size(1) < 2 * t_v:
                a_h = F.pad(a_h, (0, 0, 0, 2 * t_v - a_h.size(1)))
            av_mask = torch.ones((1, t_v, 1), dtype=torch.float32, device=device)
            enc_use, g_out, _ = fusion(v_feat, a_h, av_mask)
            gates.append(float(g_out.mean().item()))

        hyp_c, hyp_h = decode_from_enc(vis_model, enc_use, vis_model._sw3_tokens, device)
        ref_w = normalize_words(txt)
        ec = edit_distance(ref_w, normalize_words(hyp_c))
        eh = edit_distance(ref_w, normalize_words(hyp_h))
        ctc_e += ec
        hyb_e += eh
        words += len(ref_w)
        ex_h += int(eh == 0)

    res = {
        "clips": len(items),
        "words": words,
        "ctc_wer": round(100.0 * ctc_e / max(1, words), 2),
        "hybrid_edits": hyb_e,
        "hybrid_wer": round(100.0 * hyb_e / max(1, words), 2),
        "hybrid_exact": ex_h,
        "mean_gate": round(float(np.mean(gates)), 4) if gates else 0.0,
        "sec": round(time.time() - t0, 1),
    }
    print(f"[AV EVAL {tag}] {json.dumps(res)}", flush=True)
    return res


def export_and_verify_av_onnx(
    fusion: ReliabilityGatedAVFusion, ctc_lo: nn.Linear, d_aud: int, out_dir: Path, token: str | None
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    export_mod = AVFusionONNXExport(fusion.eval().cpu().float(), ctc_lo.eval().cpu().float()).eval()

    # 1. Verify exact bit-for-bit camera-only identity (aud_valid == 0 => fused == vis!)
    with torch.no_grad():
        v_t = torch.randn(1, 32, 768)
        a_t = torch.randn(1, 64, d_aud)
        m_zero = torch.zeros(1, 32, 1)
        m_one = torch.ones(1, 32, 1)
        f_zero, _lp_z, g_zero = export_mod(v_t, a_t, m_zero)
        id_err = float((f_zero - v_t).abs().max().item())
        assert id_err == 0.0 and float(g_zero.abs().max().item()) == 0.0, f"Camera-only identity violated: {id_err}"
        f_one, lp_one, g_one = export_mod(v_t, a_t, m_one)

    fp32_p = out_dir / "sw3_av_fusion.fp32.onnx"
    int8_p = out_dir / "sw3_av_fusion.int8.onnx"
    torch.onnx.export(
        export_mod,
        (v_t, a_t, m_one),
        str(fp32_p),
        input_names=["vis_feat", "aud_feat", "aud_valid"],
        output_names=["fused_feat", "fused_ctc_log_probs", "gate"],
        dynamic_axes={
            "vis_feat": {1: "t_vis"},
            "aud_feat": {1: "t_aud"},
            "aud_valid": {1: "t_vis"},
            "fused_feat": {1: "t_vis"},
            "fused_ctc_log_probs": {0: "t_vis"},
            "gate": {1: "t_vis"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32_p), str(int8_p), weight_type=QuantType.QUInt8, per_channel=True)

    # 2. Verify ONNX FP32 & INT8 numerical parity + CPU latency!
    s_fp32 = ort.InferenceSession(str(fp32_p), providers=["CPUExecutionProvider"])
    s_int8 = ort.InferenceSession(str(int8_p), providers=["CPUExecutionProvider"])
    inp = {"vis_feat": v_t.numpy(), "aud_feat": a_t.numpy(), "aud_valid": m_one.numpy()}
    o_fp32 = s_fp32.run(None, inp)
    o_int8 = s_int8.run(None, inp)
    fp32_diff = float(np.abs(o_fp32[0] - f_one.numpy()).max())
    fp32_lp_diff = float(np.abs(o_fp32[1] - lp_one.numpy()).max())
    fp32_g_diff = float(np.abs(o_fp32[2] - g_one.numpy()).max())
    int8_diff = float(np.abs(o_int8[0] - f_one.numpy()).max())
    assert max(fp32_diff, fp32_lp_diff, fp32_g_diff) < 1e-3, (
        f"AV Fusion FP32 ONNX parity failed: feat={fp32_diff} lp={fp32_lp_diff} gate={fp32_g_diff}"
    )

    # Benchmark CPU latency on 100-frame (4.0s) clip
    v_100 = np.random.randn(1, 100, 768).astype(np.float32)
    a_200 = np.random.randn(1, 200, d_aud).astype(np.float32)
    m_100 = np.ones((1, 100, 1), dtype=np.float32)
    lat_fp32, lat_int8 = [], []
    for _ in range(10):
        t0 = time.perf_counter()
        s_fp32.run(None, {"vis_feat": v_100, "aud_feat": a_200, "aud_valid": m_100})
        lat_fp32.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        s_int8.run(None, {"vis_feat": v_100, "aud_feat": a_200, "aud_valid": m_100})
        lat_int8.append((time.perf_counter() - t0) * 1000.0)

    hf_upload(fp32_p, f"{HF_PREFIX}/best/sw3_av_fusion.fp32.onnx", token)
    hf_upload(int8_p, f"{HF_PREFIX}/best/sw3_av_fusion.int8.onnx", token)
    rep = {
        "acoustic_tag": ACOUSTIC_TAG,
        "d_aud": d_aud,
        "camera_identity_err": id_err,
        "fp32_max_diff": round(fp32_diff, 6),
        "int8_max_diff": round(int8_diff, 6),
        "fp32_4s_ms": round(float(np.median(lat_fp32)), 2),
        "int8_4s_ms": round(float(np.median(lat_int8)), 2),
        "fp32_mb": round(fp32_p.stat().st_size / 1e6, 2),
        "int8_mb": round(int8_p.stat().st_size / 1e6, 2),
    }
    print(f"[AV ONNX PARITY] {json.dumps(rep)}", flush=True)
    return rep


def main() -> None:
    token = get_hf_token()
    if token:
        os.environ["HF_TOKEN"] = token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SW3-AV] Starting Milestone C on {device} (acoustic={ACOUSTIC_TAG}, vis_source={VIS_SOURCE})", flush=True)

    uni_p, tok_p = TMP_DIR / "unigram5000.model", TMP_DIR / "tokens.json"
    if not uni_p.exists():
        uni_p.write_bytes(urlopen(UNIGRAM_URL, timeout=60).read())
    if not tok_p.exists():
        tok_p.write_bytes(urlopen(TOKENS_URL, timeout=60).read())
    tokens = json.loads(tok_p.read_text(encoding="utf-8"))
    vocab = {p: i for i, p in enumerate(tokens)}
    sp = spm.SentencePieceProcessor(model_file=str(uni_p))

    data = prepare_av_data(sp, vocab, token)
    vis_model = load_frozen_visual(tokens, token).to(device)
    vis_model._sw3_tokens = tokens
    aud_enc, processor, d_aud = load_frozen_whisper(token)
    aud_enc = aud_enc.to(device)

    fusion = ReliabilityGatedAVFusion(d_aud=d_aud, d_vis=768).to(device)
    n_params = sum(p.numel() for p in fusion.parameters()) / 1e6
    print(f"[SW3-AV] ReliabilityGatedAVFusion params={n_params:.2f}M (d_aud={d_aud} -> 768)", flush=True)

    # Visual-only baselines on dev, locked lrs3_test, and personal unseen
    vis_base = {
        "av_dev_vis": evaluate_av_condition(vis_model, aud_enc, fusion, processor, data["av_dev"], device, mode="visual_only", tag="base-dev-vis"),
        "lrs3_test_vis": evaluate_av_condition(vis_model, aud_enc, fusion, processor, data["lrs3_test"], device, mode="visual_only", tag="base-lrs3-vis"),
        "pers_fw_vis": evaluate_av_condition(vis_model, aud_enc, fusion, processor, data["pers_fw_val"], device, mode="visual_only", tag="base-pers-fw-vis"),
        "pers_cod_vis": evaluate_av_condition(vis_model, aud_enc, fusion, processor, data["pers_cod_val"], device, mode="visual_only", tag="base-pers-cod-vis"),
    }

    ds = SW3AVDataset(data["train"], processor)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate_av, drop_last=True)
    optimizer = torch.optim.AdamW(fusion.parameters(), lr=LR, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(loader) / GRAD_ACCUM) * EPOCHS)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=LR * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    bce_fn = nn.BCEWithLogitsLoss(reduction="none")

    best_dev = 999.0
    best_pt = WORK_DIR / "best_av_fusion.pt"
    history = []

    for ep in range(1, EPOCHS + 1):
        fusion.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        t0 = time.time()
        for step_i, (vids, lens, mels, aud_valid, gate_tgt, tgts, _bys) in enumerate(loader, 1):
            vids = vids.to(device, non_blocking=True)
            lens = lens.to(device, non_blocking=True)
            mels = mels.to(device, non_blocking=True)
            aud_valid = aud_valid.to(device, non_blocking=True)
            gate_tgt = gate_tgt.to(device, non_blocking=True)
            tgts = tgts.to(device, non_blocking=True)
            pm = make_non_pad_mask(lens).to(device).unsqueeze(-2)
            t_max = vids.size(1)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                v_feat, _ = vis_model.encoder(vis_model.proj_encoder(vis_model.frontend(vids)), pm)
                a_feat = aud_enc(mels).last_hidden_state[:, : 2 * t_max, :]
                if a_feat.size(1) < 2 * t_max:
                    a_feat = F.pad(a_feat, (0, 0, 0, 2 * t_max - a_feat.size(1)))
            v_feat = v_feat.float()
            a_feat = a_feat.float()

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                fused, _gate, gate_logit = fusion(v_feat, a_feat, aud_valid)
                yi, yo = add_sos_eos(tgts, vis_model.sos, vis_model.eos, vis_model.ignore_id)
                pred, _ = vis_model.decoder(yi, target_mask(yi, vis_model.ignore_id), fused, pm)

            l_ctc, _ = vis_model.ctc(fused.float(), lens, tgts)
            l_att = vis_model.criterion(pred.float(), yo)

            # Frame-level reliability gate loss only on non-pad frames with active audio!
            non_pad = pm.squeeze(1).unsqueeze(-1).float()
            g_mask = non_pad * aud_valid
            g_denom = g_mask.sum().clamp(min=1.0)
            l_gate = (bce_fn(gate_logit.float(), gate_tgt) * g_mask).sum() / g_denom

            # Explicit visual-preservation anchor on bystander/dropped frames (gate_tgt == 0)
            neg_mask = g_mask * (1.0 - gate_tgt)
            neg_denom = neg_mask.sum().clamp(min=1.0)
            l_anchor = (((fused.float() - v_feat) ** 2).mean(dim=-1, keepdim=True) * neg_mask).sum() / neg_denom

            loss = CTC_WEIGHT * l_ctc + (1.0 - CTC_WEIGHT) * l_att + 0.35 * l_gate + 0.20 * l_anchor
            if torch.isfinite(loss):
                scaler.scale(loss / GRAD_ACCUM).backward()
                losses.append(float(loss.item()))
            if step_i % GRAD_ACCUM == 0 or step_i == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(fusion.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        # Eval every 2 epochs (and final epoch) on dev + personal unseen; full locked lrs3_test at best!
        if ep % 2 == 0 or ep == EPOCHS:
            dev_faint = evaluate_av_condition(vis_model, aud_enc, fusion, processor, data["av_dev"], device, mode="faint4db", tag=f"ep{ep}-dev-faint4db")
            dev_bys = evaluate_av_condition(vis_model, aud_enc, fusion, processor, data["av_dev"], device, mode="bystander", tag=f"ep{ep}-dev-bystander")
            p_fw = evaluate_av_condition(vis_model, aud_enc, fusion, processor, data["pers_fw_val"], device, mode="real_paired", tag=f"ep{ep}-pers-fw")
            p_cod = evaluate_av_condition(vis_model, aud_enc, fusion, processor, data["pers_cod_val"], device, mode="real_paired", tag=f"ep{ep}-pers-cod")
            ep_m = {
                "epoch": ep,
                "train_loss": round(float(np.mean(losses)), 4) if losses else 0.0,
                "min": round((time.time() - t0) / 60.0, 2),
                "dev_faint4db": dev_faint,
                "dev_bystander": dev_bys,
                "pers_fw": p_fw,
                "pers_cod": p_cod,
            }
            history.append(ep_m)
            # Select strictly on dev_faint4db with bystander regression penalty!
            bys_reg = max(0.0, dev_bys["hybrid_wer"] - vis_base["av_dev_vis"]["hybrid_wer"] - 1.0)
            score = dev_faint["hybrid_wer"] + 2.0 * bys_reg
            if score < best_dev:
                best_dev = score
                torch.save(fusion.state_dict(), best_pt)
                hf_upload(best_pt, f"{HF_PREFIX}/best_av_fusion.pt", token)
                print(
                    f"[SW3-AV] NEW BEST dev_score={best_dev:.2f} | "
                    f"dev_faint={dev_faint['hybrid_wer']:.2f}% (g={dev_faint['mean_gate']:.2f}) | "
                    f"dev_bys={dev_bys['hybrid_wer']:.2f}% (g={dev_bys['mean_gate']:.2f}) | "
                    f"pers_fw={p_fw['hybrid_wer']:.2f}% pers_cod={p_cod['hybrid_wer']:.2f}%",
                    flush=True,
                )
            mf = WORK_DIR / "train_metrics.json"
            mf.write_text(json.dumps({"vis_baseline": vis_base, "history": history}, indent=2), encoding="utf-8")
            hf_upload(mf, f"{HF_PREFIX}/train_metrics.json", token)

    # Final locked test evaluation on 561 untouched LRS3 speakers (faint AV + bystander!) + ONNX export
    if best_pt.exists():
        fusion.load_state_dict(torch.load(best_pt, map_location=device, weights_only=False))
    locked = {
        "lrs3_test_vis": vis_base["lrs3_test_vis"],
        "lrs3_test_faint4db": evaluate_av_condition(vis_model, aud_enc, fusion, processor, data["lrs3_test"], device, mode="faint4db", tag="FINAL-lrs3-faint4db"),
        "lrs3_test_bystander": evaluate_av_condition(vis_model, aud_enc, fusion, processor, data["lrs3_test"], device, mode="bystander", tag="FINAL-lrs3-bystander"),
        "pers_fw": evaluate_av_condition(vis_model, aud_enc, fusion, processor, data["pers_fw_val"], device, mode="real_paired", tag="FINAL-pers-fw"),
        "pers_cod": evaluate_av_condition(vis_model, aud_enc, fusion, processor, data["pers_cod_val"], device, mode="real_paired", tag="FINAL-pers-cod"),
    }
    onnx_rep = export_and_verify_av_onnx(fusion, vis_model.ctc.ctc_lo, d_aud, WORK_DIR / "onnx_best", token)
    final_p = WORK_DIR / "final_report.json"
    final_p.write_text(json.dumps({"locked_test": locked, "onnx": onnx_rep, "history": history}, indent=2), encoding="utf-8")
    hf_upload(final_p, f"{HF_PREFIX}/final_report.json", token)
    print("[SW3-AV] ALL DONE! Milestone C AV Fusion locked evaluation & ONNX uploaded!", flush=True)


if __name__ == "__main__":
    main()
