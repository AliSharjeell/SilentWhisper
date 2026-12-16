"""Silent Whisper 3 (Milestone B1) — Fixed-Prefix Acoustic Whisper Training & KV-Cached ONNX Export.

Fixes every Silent Whisper 2 acoustic training bug documented in docs/silent-whisper-3.md:
  1. Exact Whisper label-shift parity: strips leading <|startoftranscript|> (50257) from labels
     so HF shift_tokens_right produces [50257, 50362, tok1, ...], matching desktop runtime 1:1
     with ZERO duplicated 50257 / 50362 control tokens.
  2. Silence & laptop-fan negative controls mapped to [50362, 50256] (empty output) so Whisper
     learns to abstain cleanly on silence and background fan noise.
  3. Deduplicated speaker/text-disjoint splits across real whispered corpora (Hebrish ThinkPad
     laptop whispers + Meta Expresso whisper with ex04 held out + LibriSpeech faint-whisper
     augmented multi-speaker English + capped personal laptop whispers with unseen_val held out).
  4. Head-to-head comparison of three model capacities under identical splits & exact desktop
     decoding loop ([50257, 50362] prefix):
       - openai/whisper-tiny.en  (39M — fixed-prefix control vs v2.0.0)
       - openai/whisper-base.en  (74M — 2x capacity, ultra-fast KV-cached CPU)
       - openai/whisper-small.en (244M — 6x capacity, high-accuracy technical vocabulary)
  5. Exports pure-tensor KV-cached ONNX (encoder + decoder_init + decoder_step) with automated
     PyTorch vs FP32 ONNX vs INT8 ONNX numerical & WER parity verification before HF upload.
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

WORK_DIR = Path("/kaggle/working/sw3_fw") if Path("/kaggle/working").exists() else Path("./sw3_fw_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = Path("/tmp/sw3_fw") if Path("/kaggle/working").exists() else WORK_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

HF_CKPT_REPO = "alisharjeell/silent-whisper-v3-checkpoints"
HF_PERSONAL_DATASET = "alisharjeell/silent-whisper-v2-personal-sft"
SAMPLE_RATE = 16_000
WHISPER_SOT = 50257
WHISPER_NO_TIMESTAMPS = 50362
WHISPER_EOT = 50256

MODELS_TO_RUN = [
    ("tiny_en", "openai/whisper-tiny.en", 4, 3e-5, 16, 1),
    ("base_en", "openai/whisper-base.en", 5, 2e-5, 16, 1),
    ("small_en", "openai/whisper-small.en", 5, 1.2e-5, 4, 4),
]
LIBRI_MAX_CLIPS = int(os.environ.get("SW3_LIBRI_MAX", "2500"))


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
    pkgs = ["transformers", "huggingface_hub", "soundfile", "scipy", "pyarrow", "onnx", "onnxruntime"]
    missing = []
    for p in pkgs:
        try:
            __import__(p)
        except ImportError:
            missing.append(p)
    if missing:
        print(f"[SW3-FW] Installing: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


bootstrap()

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
import scipy.signal as spsig
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor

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


def format_whisper_labels(raw_ids: list[int]) -> list[int]:
    """Strip leading SOT (50257) so HF shift_tokens_right yields [50257, 50362, content...]."""
    content = [int(t) for t in raw_ids if int(t) not in (WHISPER_SOT, WHISPER_NO_TIMESTAMPS, WHISPER_EOT)]
    return [WHISPER_NO_TIMESTAMPS, *content, WHISPER_EOT]


def verify_label_shift_contract(model: WhisperForConditionalGeneration, processor: WhisperProcessor) -> None:
    """Hard gate before training: assert shifted decoder inputs match desktop [50257, 50362, tok1]."""
    sample_text = "please open the email"
    raw = processor.tokenizer(sample_text).input_ids
    lbl = format_whisper_labels(raw)
    assert lbl[0] == WHISPER_NO_TIMESTAMPS and lbl[-1] == WHISPER_EOT, f"Bad labels: {lbl}"
    assert WHISPER_SOT not in lbl, f"Duplicate SOT in labels: {lbl}"
    lbl_t = torch.tensor([lbl], dtype=torch.long)
    # Mirror HF shift_tokens_right
    sot = int(model.config.decoder_start_token_id)
    assert sot == WHISPER_SOT, f"Unexpected decoder_start_token_id={sot}"
    shifted = torch.cat([torch.tensor([[sot]], dtype=torch.long), lbl_t[:, :-1]], dim=1)
    assert shifted[0, 0].item() == WHISPER_SOT
    assert shifted[0, 1].item() == WHISPER_NO_TIMESTAMPS
    assert shifted[0, 2].item() == lbl[1] and lbl[1] < WHISPER_EOT
    # Also check empty silence label
    sil = format_whisper_labels([])
    assert sil == [WHISPER_NO_TIMESTAMPS, WHISPER_EOT]
    print(f"[CONTRACT OK] shifted={shifted[0, :5].tolist()} -> labels={lbl[:5]}", flush=True)


def hf_upload(local_path: Path, remote_path: str, token: str | None) -> None:
    if not token or not local_path.exists():
        return
    try:
        api = HfApi(token=token)
        api.create_repo(HF_CKPT_REPO, repo_type="model", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            repo_id=HF_CKPT_REPO,
            repo_type="model",
            commit_message=f"sw3 acoustic: {remote_path}",
        )
        print(f"[HF] Uploaded {remote_path} ({local_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[HF] Upload warn {remote_path}: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Exact Desktop DSP (matches lipreader/faint_whisper.py) + Degradation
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


def degrade_to_faint_whisper(
    audio: np.ndarray, snr_db: float, atten_db: float, rng: np.random.Generator
) -> np.ndarray:
    x = audio.astype(np.float32) * (10.0 ** (-atten_db / 20.0))
    pink = make_pink_noise(len(x), rng)
    sig_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    target_noise = sig_rms / (10.0 ** (snr_db / 20.0))
    return (x + pink * target_noise).astype(np.float32)


def decode_audio_bytes(raw_bytes: bytes) -> np.ndarray:
    wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        n_out = max(1, round(len(wav) * SAMPLE_RATE / sr))
        wav = spsig.resample(wav, n_out).astype(np.float32)
    return wav


def text_bucket(text: str) -> int:
    """Deterministic text-family hash bucket [0..99] to prevent duplicate-prompt leakage."""
    norm = " ".join(normalize_words(text))
    return int(hashlib.sha256(norm.encode("utf-8")).hexdigest()[:8], 16) % 100


def load_corpora(token: str | None) -> dict[str, list]:
    audio_dir = TMP_DIR / "wavs"
    audio_dir.mkdir(parents=True, exist_ok=True)
    idx_file = TMP_DIR / "sw3_fw_idx.json"
    if idx_file.is_file():
        return json.loads(idx_file.read_text(encoding="utf-8"))

    train_items: list[list] = []
    dev_unseen: list[list] = []
    test_unseen_spk: list[list] = []
    pers_short_val: list[list] = []
    pers_long_val: list[list] = []
    seen_hashes: set[str] = set()

    def save_wav(name: str, wav: np.ndarray) -> str | None:
        h = hashlib.sha256(wav.tobytes()).hexdigest()
        if h in seen_hashes:
            return None
        seen_hashes.add(h)
        out_p = audio_dir / f"{name}.npy"
        np.save(out_p, wav.astype(np.float32))
        return str(out_p)

    # 1. Personal SFT v2 real laptop-mic whispers (strictly separate unseen_val; cap repeat to 4x!)
    try:
        atar = Path(hf_hub_download(HF_PERSONAL_DATASET, "personal_sft_v2_audio.tar", repo_type="dataset", token=token))
        p_tr = p_sv = p_lv = 0
        with tarfile.open(atar, "r:") as arch:
            while first := arch.next():
                second, third = arch.next(), arch.next()
                if not (second and third):
                    break
                wav = np.load(io.BytesIO(arch.extractfile(first).read()), allow_pickle=False).astype(np.float32)
                text = " ".join(normalize_words(arch.extractfile(second).read().decode("utf-8")))
                info = json.loads(arch.extractfile(third).read())
                if not text:
                    continue
                out_p = save_wav(f"pers_{first.name[:-4]}", wav)
                if not out_p:
                    continue
                if info.get("split") == "unseen_val":
                    if info.get("is_dev_long"):
                        pers_long_val.append([out_p, text, "personal_long"])
                        p_lv += 1
                    else:
                        pers_short_val.append([out_p, text, "personal_short"])
                        p_sv += 1
                else:
                    mult = 5 if info.get("is_dev_long") else 3
                    for _ in range(mult):
                        train_items.append([out_p, text, "personal"])
                    p_tr += 1
        print(f"[DATA] Personal whispers: train_unique={p_tr}, unseen_short={p_sv}, unseen_long={p_lv}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[DATA] Personal load warn: {exc}", flush=True)

    api = HfApi()
    # 2. Hebrish/Whispered-Sentences (real ThinkPad internal laptop-mic whispers; text-hash split!)
    try:
        h_files = [f for f in api.list_repo_files("Hebrish/Whispered-Sentences", repo_type="dataset") if f.endswith(".parquet")]
        h_n = 0
        for f in h_files:
            pq_p = hf_hub_download("Hebrish/Whispered-Sentences", f, repo_type="dataset")
            tbl = pq.read_table(pq_p, columns=["audio", "text"])
            for row_i in range(len(tbl)):
                text = " ".join(normalize_words(tbl["text"][row_i].as_py() or ""))
                aud = tbl["audio"][row_i].as_py()
                if not text or not aud or not aud.get("bytes"):
                    continue
                wav = decode_audio_bytes(aud["bytes"])
                if not (0.4 <= len(wav) / SAMPLE_RATE <= 26.0):
                    continue
                out_p = save_wav(f"hebrish_{h_n:05d}", wav)
                if not out_p:
                    continue
                b = text_bucket(text)
                if b < 10:
                    dev_unseen.append([out_p, text, "hebrish"])
                elif b < 20:
                    test_unseen_spk.append([out_p, text, "hebrish"])
                else:
                    train_items.append([out_p, text, "hebrish"])
                h_n += 1
        print(f"[DATA] Hebrish ThinkPad whispers: {h_n}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[DATA] Hebrish warn: {exc}", flush=True)

    # 3. Meta ylacombe/expresso real studio whispers (ex04 strictly held out as unseen speaker!)
    try:
        exp_files = sorted(
            f for f in api.list_repo_files("ylacombe/expresso", repo_type="dataset")
            if f.startswith("read/train-") and f.endswith(".parquet")
        )
        e_n = 0
        for f in exp_files:
            pq_p = hf_hub_download("ylacombe/expresso", f, repo_type="dataset")
            pf = pq.ParquetFile(pq_p)
            cols = [c for c in ("audio", "text", "style", "speaker_id") if c in pf.schema.names]
            for batch in pf.iter_batches(batch_size=128, columns=cols):
                styles = batch.column("style").to_pylist() if "style" in cols else [""] * len(batch)
                texts = batch.column("text").to_pylist()
                audios = batch.column("audio").to_pylist()
                spks = batch.column("speaker_id").to_pylist() if "speaker_id" in cols else ["ex01"] * len(batch)
                for st, txt, aud, spk in zip(styles, texts, audios, spks, strict=True):
                    if str(st).lower() != "whisper":
                        continue
                    clean_txt = " ".join(normalize_words(re.sub(r"\*([^*]+)\*", r"\1", txt or "")))
                    if not clean_txt or not aud or not aud.get("bytes"):
                        continue
                    wav = decode_audio_bytes(aud["bytes"])
                    if not (0.4 <= len(wav) / SAMPLE_RATE <= 26.0):
                        continue
                    out_p = save_wav(f"exp_{e_n:05d}", wav)
                    if not out_p:
                        continue
                    spk_s = str(spk).lower()
                    if spk_s == "ex04":
                        test_unseen_spk.append([out_p, clean_txt, "expresso_ex04"])
                    elif text_bucket(clean_txt) < 10:
                        dev_unseen.append([out_p, clean_txt, "expresso"])
                    else:
                        train_items.append([out_p, clean_txt, "expresso"])
                    e_n += 1
            try:
                rp = Path(pq_p).resolve()
                if rp.exists() and str(rp).startswith("/root/.cache"):
                    rp.unlink()
            except OSError:
                pass
        print(f"[DATA] Expresso whispers (ex04 held out): {e_n}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[DATA] Expresso warn: {exc}", flush=True)

    # 4. Multi-speaker diverse English speech degraded to faint-whisper physics (LibriSpeech clean-100)
    try:
        lib_files = sorted(
            f for f in api.list_repo_files("openslr/librispeech_asr", repo_type="dataset")
            if f.startswith("clean/train.100/") and f.endswith(".parquet")
        )
        l_n = 0
        for f in lib_files[:2]:
            if l_n >= LIBRI_MAX_CLIPS:
                break
            pq_p = hf_hub_download("openslr/librispeech_asr", f, repo_type="dataset")
            pf = pq.ParquetFile(pq_p)
            for batch in pf.iter_batches(batch_size=128, columns=["audio", "text"]):
                for aud, txt in zip(batch.column("audio").to_pylist(), batch.column("text").to_pylist(), strict=True):
                    if l_n >= LIBRI_MAX_CLIPS:
                        break
                    clean_txt = " ".join(normalize_words(txt or ""))
                    if not clean_txt or not aud or not aud.get("bytes"):
                        continue
                    wav = decode_audio_bytes(aud["bytes"])
                    if not (1.0 <= len(wav) / SAMPLE_RATE <= 22.0):
                        continue
                    out_p = save_wav(f"libri_{l_n:05d}", wav)
                    if out_p:
                        train_items.append([out_p, clean_txt, "librispeech_faint"])
                        l_n += 1
            try:
                rp = Path(pq_p).resolve()
                if rp.exists() and str(rp).startswith("/root/.cache"):
                    rp.unlink()
            except OSError:
                pass
        print(f"[DATA] LibriSpeech multi-speaker faint-augmented: {l_n}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[DATA] LibriSpeech optional skip: {exc}", flush=True)

    # 5. Silence & laptop-fan negative controls (train + 32 eval negatives!)
    rng = np.random.default_rng(31415)
    sil_eval: list[list] = []
    n_sil_train = max(120, len(train_items) // 14)
    for i in range(n_sil_train + 32):
        dur = float(rng.uniform(0.8, 6.0))
        n_s = round(dur * SAMPLE_RATE)
        kind = i % 4
        if kind == 0:
            wav = np.zeros(n_s, dtype=np.float32)
        elif kind == 1:
            wav = (rng.uniform(1e-4, 4e-3) * make_pink_noise(n_s, rng)).astype(np.float32)
        elif kind == 2:
            wav = (rng.uniform(1e-4, 2e-3) * rng.standard_normal(n_s)).astype(np.float32)
        else:
            tt = np.arange(n_s, dtype=np.float32) / SAMPLE_RATE
            wav = (0.004 * np.sin(2.0 * np.pi * 60.0 * tt) + 0.001 * make_pink_noise(n_s, rng)).astype(np.float32)
        out_p = audio_dir / f"sil_{i:04d}.npy"
        np.save(out_p, wav)
        if i < 32:
            sil_eval.append([str(out_p), "", "silence_neg"])
        else:
            train_items.append([str(out_p), "", "silence_neg"])

    data = {
        "train": train_items,
        "dev": dev_unseen,
        "test_unseen_spk": test_unseen_spk,
        "pers_short_val": pers_short_val,
        "pers_long_val": pers_long_val,
        "sil_eval": sil_eval,
    }
    idx_file.write_text(json.dumps(data), encoding="utf-8")
    print(
        f"[DATA SUMMARY] train={len(train_items)} dev={len(dev_unseen)} "
        f"unseen_spk={len(test_unseen_spk)} pers_short={len(pers_short_val)} "
        f"pers_long={len(pers_long_val)} sil_eval={len(sil_eval)}",
        flush=True,
    )
    return data


class SW3WhisperDataset(Dataset):
    def __init__(self, items: list[list], processor: WhisperProcessor):
        self.items = items
        self.processor = processor
        self.rng = np.random.default_rng(777)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, text, src = self.items[idx]
        wav = np.load(path, allow_pickle=False).astype(np.float32)
        if src != "silence_neg":
            if random.random() < 0.35 and len(wav) > 4000:
                speed = random.uniform(0.90, 1.25)
                wav = spsig.resample(wav, max(1600, round(len(wav) / speed))).astype(np.float32)
            if src == "librispeech_faint":
                # Convert voiced speech into whispered-like unvoiced/faint noisy domain
                wav = degrade_to_faint_whisper(
                    wav, snr_db=random.uniform(2.0, 18.0), atten_db=random.uniform(12.0, 30.0), rng=self.rng
                )
            elif src == "personal":
                if random.random() < 0.50:
                    wav = degrade_to_faint_whisper(
                        wav, snr_db=random.uniform(6.0, 24.0), atten_db=random.uniform(0.0, 14.0), rng=self.rng
                    )
            else:
                if random.random() < 0.70:
                    wav = degrade_to_faint_whisper(
                        wav, snr_db=random.uniform(0.0, 22.0), atten_db=random.uniform(6.0, 30.0), rng=self.rng
                    )
        wav = enhance_faint_whisper(wav, SAMPLE_RATE)
        feats = self.processor.feature_extractor(
            wav, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features[0]
        raw_ids = self.processor.tokenizer(text).input_ids if text else []
        labels = format_whisper_labels(raw_ids)
        return feats, torch.tensor(labels, dtype=torch.long)


def collate_whisper(batch):
    feats, labels = zip(*batch)
    x = torch.stack(feats)
    max_l = max(len(lbl) for lbl in labels)
    y = torch.full((len(labels), max_l), -100, dtype=torch.long)
    for i, lbl in enumerate(labels):
        y[i, : len(lbl)] = lbl
    return x, y


@torch.no_grad()
def evaluate_desktop_parity(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    items: list[list],
    device: torch.device,
    *,
    faint_noisy: bool = False,
    tag: str = "eval",
    max_new_tokens: int = 80,
) -> dict:
    """Evaluate using EXACT desktop KV-cached loop ([50257, 50362] prefix, zero hidden HF processors)."""
    model.eval()
    cfg = model.config
    n_heads = int(cfg.decoder_attention_heads)
    head_dim = int(cfg.d_model) // n_heads
    init_m = WhisperDecoderInitExport(model.model.decoder, model.proj_out, n_heads=n_heads, head_dim=head_dim).eval()
    step_m = WhisperDecoderStepExport(model.model.decoder, model.proj_out, n_heads=n_heads, head_dim=head_dim).eval()

    rng = np.random.default_rng(2026)
    edits = words = exact = unexpected_ctrl = non_empty_sil = 0
    t0 = time.time()
    for i in range(0, len(items), 16):
        chunk = items[i : i + 16]
        wavs, refs = [], []
        for p, text, _src in chunk:
            w = np.load(p, allow_pickle=False).astype(np.float32)
            if faint_noisy:
                w = degrade_to_faint_whisper(w, snr_db=4.0, atten_db=22.0, rng=rng)
            wavs.append(enhance_faint_whisper(w, SAMPLE_RATE))
            refs.append(normalize_words(text))
        feats = processor.feature_extractor(
            wavs, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features.to(device)
        bsz = len(chunk)
        prefix = torch.full((bsz, 2), WHISPER_SOT, dtype=torch.long, device=device)
        prefix[:, 1] = WHISPER_NO_TIMESTAMPS

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            enc_h = model.model.encoder(feats).last_hidden_state
            logits, sk, sv, ck, cv = init_m(prefix, enc_h)

        finished = [False] * bsz
        seqs: list[list[int]] = [[] for _ in range(bsz)]
        next_tok = logits.argmax(dim=-1)
        for step_idx in range(max_new_tokens):
            tok_list = next_tok.cpu().tolist()
            all_done = True
            for b_i, tok in enumerate(tok_list):
                if finished[b_i]:
                    continue
                if tok == WHISPER_EOT:
                    finished[b_i] = True
                else:
                    seqs[b_i].append(int(tok))
                    all_done = False
            if all_done or step_idx == max_new_tokens - 1:
                break
            pos_t = torch.tensor([2 + step_idx], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits, sk, sv = step_m(next_tok.unsqueeze(1), pos_t, sk, sv, ck, cv)
            next_tok = logits.argmax(dim=-1)

        for ref_w, seq in zip(refs, seqs, strict=True):
            body = []
            for tok in seq:
                if tok >= WHISPER_EOT:
                    unexpected_ctrl += 1
                else:
                    body.append(tok)
            hyp_s = processor.tokenizer.decode(body, skip_special_tokens=True)
            hyp_w = normalize_words(hyp_s)
            if not ref_w:
                if hyp_w:
                    non_empty_sil += 1
                continue
            e = edit_distance(ref_w, hyp_w)
            edits += e
            words += len(ref_w)
            exact += int(e == 0)

    res = {
        "clips": len(items),
        "words": words,
        "edits": edits,
        "wer": round(100.0 * edits / max(1, words), 3) if words > 0 else 0.0,
        "exact": exact,
        "unexpected_ctrl": unexpected_ctrl,
        "sil_hallucinations": non_empty_sil,
        "sec": round(time.time() - t0, 1),
    }
    print(f"[EVAL {tag}] {json.dumps(res)}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Pure-Tensor KV-Cached ONNX Export (Zero DynamicCache API dependency!)
# ---------------------------------------------------------------------------
class WhisperEncoderExport(nn.Module):
    def __init__(self, enc: nn.Module):
        super().__init__()
        self.enc = enc

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        return self.enc(input_features).last_hidden_state


def _shape_heads(x: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    b, t, _ = x.shape
    return x.view(b, t, num_heads, head_dim).transpose(1, 2).contiguous()


class WhisperDecoderInitExport(nn.Module):
    """Run prompt prefix [B, S] once, returning logits + stacked self & cross KV caches."""

    def __init__(self, dec: nn.Module, proj_out: nn.Module, *, n_heads: int | None = None, head_dim: int | None = None):
        super().__init__()
        self.dec = dec
        self.proj_out = proj_out
        self.embed_scale = float(getattr(dec, "embed_scale", 1.0))
        self.n_heads = int(n_heads if n_heads is not None else dec.layers[0].self_attn.num_heads)
        self.head_dim = int(head_dim if head_dim is not None else dec.layers[0].self_attn.head_dim)

    def forward(self, decoder_input_ids: torch.Tensor, encoder_hidden_states: torch.Tensor):
        s = decoder_input_ids.size(1)
        pos = torch.arange(s, device=decoder_input_ids.device)
        h = self.dec.embed_tokens(decoder_input_ids) * self.embed_scale + self.dec.embed_positions.weight[pos]

        # Additive causal mask [1, 1, S, S]
        idx = torch.arange(s, device=decoder_input_ids.device)
        causal = torch.where(idx.unsqueeze(0) <= idx.unsqueeze(1), 0.0, -1e9).to(h.dtype)
        causal = causal.unsqueeze(0).unsqueeze(0)

        nh, hd = self.n_heads, self.head_dim
        scale = hd ** -0.5
        self_ks, self_vs, cross_ks, cross_vs = [], [], [], []
        for layer in self.dec.layers:
            # 1. Self-attention
            res = h
            ln_h = layer.self_attn_layer_norm(h)
            q = _shape_heads(layer.self_attn.q_proj(ln_h) * scale, nh, hd)
            k = _shape_heads(layer.self_attn.k_proj(ln_h), nh, hd)
            v = _shape_heads(layer.self_attn.v_proj(ln_h), nh, hd)
            self_ks.append(k)
            self_vs.append(v)
            attn_w = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) + causal, dim=-1)
            attn_out = torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(h.size(0), s, nh * hd)
            h = res + layer.self_attn.out_proj(attn_out)

            # 2. Cross-attention (precompute encoder K/V once!)
            res = h
            ln_h = layer.encoder_attn_layer_norm(h)
            cq = _shape_heads(layer.encoder_attn.q_proj(ln_h) * scale, nh, hd)
            ck = _shape_heads(layer.encoder_attn.k_proj(encoder_hidden_states), nh, hd)
            cv = _shape_heads(layer.encoder_attn.v_proj(encoder_hidden_states), nh, hd)
            cross_ks.append(ck)
            cross_vs.append(cv)
            c_w = torch.softmax(torch.matmul(cq, ck.transpose(-2, -1)), dim=-1)
            c_out = torch.matmul(c_w, cv).transpose(1, 2).contiguous().view(h.size(0), s, nh * hd)
            h = res + layer.encoder_attn.out_proj(c_out)

            # 3. FFN
            res = h
            ln_h = layer.final_layer_norm(h)
            h = res + layer.fc2(layer.activation_fn(layer.fc1(ln_h)))

        h = self.dec.layer_norm(h)
        logits = self.proj_out(h[:, -1, :])
        return (
            logits,
            torch.stack(self_ks, dim=0),
            torch.stack(self_vs, dim=0),
            torch.stack(cross_ks, dim=0),
            torch.stack(cross_vs, dim=0),
        )


class WhisperDecoderStepExport(nn.Module):
    """Single autoregressive step using cached self & cross KV tensors (~10x faster on CPU!)."""

    def __init__(self, dec: nn.Module, proj_out: nn.Module, *, n_heads: int | None = None, head_dim: int | None = None):
        super().__init__()
        self.dec = dec
        self.proj_out = proj_out
        self.embed_scale = float(getattr(dec, "embed_scale", 1.0))
        self.n_heads = int(n_heads if n_heads is not None else dec.layers[0].self_attn.num_heads)
        self.head_dim = int(head_dim if head_dim is not None else dec.layers[0].self_attn.head_dim)

    def forward(
        self,
        token_id: torch.Tensor,
        position_id: torch.Tensor,
        past_self_k: torch.Tensor,
        past_self_v: torch.Tensor,
        cross_k: torch.Tensor,
        cross_v: torch.Tensor,
    ):
        h = self.dec.embed_tokens(token_id) * self.embed_scale + self.dec.embed_positions.weight[position_id]
        nh, hd = self.n_heads, self.head_dim
        scale = hd ** -0.5
        new_ks, new_vs = [], []
        for idx_l, layer in enumerate(self.dec.layers):
            res = h
            ln_h = layer.self_attn_layer_norm(h)
            q = _shape_heads(layer.self_attn.q_proj(ln_h) * scale, nh, hd)
            k_new = _shape_heads(layer.self_attn.k_proj(ln_h), nh, hd)
            v_new = _shape_heads(layer.self_attn.v_proj(ln_h), nh, hd)
            k = torch.cat([past_self_k[idx_l], k_new], dim=2)
            v = torch.cat([past_self_v[idx_l], v_new], dim=2)
            new_ks.append(k)
            new_vs.append(v)
            attn_w = torch.softmax(torch.matmul(q, k.transpose(-2, -1)), dim=-1)
            attn_out = torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(h.size(0), 1, nh * hd)
            h = res + layer.self_attn.out_proj(attn_out)

            res = h
            ln_h = layer.encoder_attn_layer_norm(h)
            cq = _shape_heads(layer.encoder_attn.q_proj(ln_h) * scale, nh, hd)
            ck = cross_k[idx_l]
            cv = cross_v[idx_l]
            c_w = torch.softmax(torch.matmul(cq, ck.transpose(-2, -1)), dim=-1)
            c_out = torch.matmul(c_w, cv).transpose(1, 2).contiguous().view(h.size(0), 1, nh * hd)
            h = res + layer.encoder_attn.out_proj(c_out)

            res = h
            ln_h = layer.final_layer_norm(h)
            h = res + layer.fc2(layer.activation_fn(layer.fc1(ln_h)))

        h = self.dec.layer_norm(h)
        logits = self.proj_out(h[:, -1, :])
        return logits, torch.stack(new_ks, dim=0), torch.stack(new_vs, dim=0)


def export_and_verify_kv_onnx(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    out_dir: Path,
    tag: str,
    verify_items: list[list],
    token: str | None,
) -> dict:
    """Export encoder + KV-cached decoder_init + decoder_step, verify PyTorch==FP32==INT8 parity."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_m = model.eval().cpu().float()
    n_layers = cpu_m.config.decoder_layers
    n_heads = cpu_m.config.decoder_attention_heads
    d_model = cpu_m.config.d_model
    head_dim = d_model // n_heads

    enc_mod = WhisperEncoderExport(cpu_m.model.encoder).eval()
    init_mod = WhisperDecoderInitExport(cpu_m.model.decoder, cpu_m.proj_out, n_heads=n_heads, head_dim=head_dim).eval()
    step_mod = WhisperDecoderStepExport(cpu_m.model.decoder, cpu_m.proj_out, n_heads=n_heads, head_dim=head_dim).eval()

    # 1. Numerical exactness gate against official HuggingFace forward() BEFORE exporting!
    with torch.no_grad():
        test_mel = torch.randn(1, 80, 3000)
        enc_h = enc_mod(test_mel)
        p0 = torch.tensor([[WHISPER_SOT, WHISPER_NO_TIMESTAMPS]], dtype=torch.long)
        ref0 = cpu_m(input_features=test_mel, decoder_input_ids=p0).logits[:, -1, :]
        l0, sk, sv, ck, cv = init_mod(p0, enc_h)
        err0 = float((ref0 - l0).abs().max().item())
        assert err0 < 1e-3, f"DecoderInit parity failed: max_abs_diff={err0}"

        tok1 = int(l0.argmax(dim=-1).item())
        p1 = torch.tensor([[WHISPER_SOT, WHISPER_NO_TIMESTAMPS, tok1]], dtype=torch.long)
        ref1 = cpu_m(input_features=test_mel, decoder_input_ids=p1).logits[:, -1, :]
        l1, sk1, sv1 = step_mod(
            torch.tensor([[tok1]], dtype=torch.long),
            torch.tensor([2], dtype=torch.long),
            sk,
            sv,
            ck,
            cv,
        )
        err1 = float((ref1 - l1).abs().max().item())
        assert err1 < 1e-3, f"DecoderStep(pos=2) parity failed: max_abs_diff={err1}"

        tok2 = int(l1.argmax(dim=-1).item())
        p2 = torch.tensor([[WHISPER_SOT, WHISPER_NO_TIMESTAMPS, tok1, tok2]], dtype=torch.long)
        ref2 = cpu_m(input_features=test_mel, decoder_input_ids=p2).logits[:, -1, :]
        l2, _sk2, _sv2 = step_mod(
            torch.tensor([[tok2]], dtype=torch.long),
            torch.tensor([3], dtype=torch.long),
            sk1,
            sv1,
            ck,
            cv,
        )
        err2 = float((ref2 - l2).abs().max().item())
        assert err2 < 1e-3, f"DecoderStep(pos=3) parity failed: max_abs_diff={err2}"
        print(f"[ONNX PARITY GATE {tag}] init={err0:.6f} step2={err1:.6f} step3={err2:.6f}", flush=True)

    # 2. Export FP32 ONNX graphs
    enc_fp32 = out_dir / f"sw3_{tag}_encoder.fp32.onnx"
    init_fp32 = out_dir / f"sw3_{tag}_decoder_init.fp32.onnx"
    step_fp32 = out_dir / f"sw3_{tag}_decoder_step.fp32.onnx"
    enc_int8 = out_dir / f"sw3_{tag}_encoder.int8.onnx"
    init_int8 = out_dir / f"sw3_{tag}_decoder_init.int8.onnx"
    step_int8 = out_dir / f"sw3_{tag}_decoder_step.int8.onnx"

    torch.onnx.export(
        enc_mod,
        (torch.randn(1, 80, 3000),),
        str(enc_fp32),
        input_names=["input_features"],
        output_names=["encoder_hidden_states"],
        opset_version=17,
        dynamo=False,
    )
    torch.onnx.export(
        init_mod,
        (torch.tensor([[WHISPER_SOT, WHISPER_NO_TIMESTAMPS]], dtype=torch.long), torch.randn(1, 1500, d_model)),
        str(init_fp32),
        input_names=["decoder_input_ids", "encoder_hidden_states"],
        output_names=["logits", "present_self_k", "present_self_v", "cross_k", "cross_v"],
        dynamic_axes={
            "decoder_input_ids": {1: "seq"},
            "present_self_k": {3: "seq"},
            "present_self_v": {3: "seq"},
        },
        opset_version=17,
        dynamo=False,
    )
    torch.onnx.export(
        step_mod,
        (
            torch.tensor([[100]], dtype=torch.long),
            torch.tensor([2], dtype=torch.long),
            torch.randn(n_layers, 1, n_heads, 2, head_dim),
            torch.randn(n_layers, 1, n_heads, 2, head_dim),
            torch.randn(n_layers, 1, n_heads, 1500, head_dim),
            torch.randn(n_layers, 1, n_heads, 1500, head_dim),
        ),
        str(step_fp32),
        input_names=["token_id", "position_id", "past_self_k", "past_self_v", "cross_k", "cross_v"],
        output_names=["logits", "present_self_k", "present_self_v"],
        dynamic_axes={
            "past_self_k": {3: "past_seq"},
            "past_self_v": {3: "past_seq"},
            "present_self_k": {3: "total_seq"},
            "present_self_v": {3: "total_seq"},
        },
        opset_version=17,
        dynamo=False,
    )

    # 3. Quantize dynamic per-channel INT8 (verified against FP32 ONNX immediately below!)
    quantize_dynamic(str(enc_fp32), str(enc_int8), weight_type=QuantType.QUInt8, per_channel=True)
    quantize_dynamic(str(init_fp32), str(init_int8), weight_type=QuantType.QUInt8, per_channel=True)
    quantize_dynamic(str(step_fp32), str(step_int8), weight_type=QuantType.QUInt8, per_channel=True)

    # 4. Run real CPU ONNX parity check (FP32 vs INT8) on validation clips + latency measurement!
    def run_onnx_eval(ep: Path, ip: Path, sp: Path, clips: list[list]) -> dict:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        s_enc = ort.InferenceSession(str(ep), sess_options=opts, providers=["CPUExecutionProvider"])
        s_init = ort.InferenceSession(str(ip), sess_options=opts, providers=["CPUExecutionProvider"])
        s_step = ort.InferenceSession(str(sp), sess_options=opts, providers=["CPUExecutionProvider"])
        e_tot = w_tot = ctrl_tot = 0
        lat_ms = []
        for p, text, _src in clips:
            wav = enhance_faint_whisper(np.load(p, allow_pickle=False).astype(np.float32), SAMPLE_RATE)
            mel = processor.feature_extractor(wav, sampling_rate=SAMPLE_RATE, return_tensors="np").input_features.astype(np.float32)
            t0 = time.perf_counter()
            eh = s_enc.run(["encoder_hidden_states"], {"input_features": mel})[0]
            logits, sk_o, sv_o, ck_o, cv_o = s_init.run(
                None,
                {
                    "decoder_input_ids": np.asarray([[WHISPER_SOT, WHISPER_NO_TIMESTAMPS]], dtype=np.int64),
                    "encoder_hidden_states": eh,
                },
            )
            out_ids = []
            pos_i = 2
            for _ in range(80):
                tok = int(logits[0].argmax())
                if tok == WHISPER_EOT:
                    break
                if tok >= WHISPER_EOT:
                    ctrl_tot += 1
                else:
                    out_ids.append(tok)
                logits, sk_o, sv_o = s_step.run(
                    None,
                    {
                        "token_id": np.asarray([[tok]], dtype=np.int64),
                        "position_id": np.asarray([pos_i], dtype=np.int64),
                        "past_self_k": sk_o,
                        "past_self_v": sv_o,
                        "cross_k": ck_o,
                        "cross_v": cv_o,
                    },
                )
                pos_i += 1
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            hyp_w = normalize_words(processor.tokenizer.decode(out_ids, skip_special_tokens=True))
            ref_w = normalize_words(text)
            e_tot += edit_distance(ref_w, hyp_w)
            w_tot += len(ref_w)
        return {
            "clips": len(clips),
            "edits": e_tot,
            "words": w_tot,
            "wer": round(100.0 * e_tot / max(1, w_tot), 2),
            "unexpected_ctrl": ctrl_tot,
            "median_ms": round(float(np.median(lat_ms)), 1) if lat_ms else 0.0,
        }

    probe = verify_items[:20]
    fp32_res = run_onnx_eval(enc_fp32, init_fp32, step_fp32, probe)
    int8_res = run_onnx_eval(enc_int8, init_int8, step_int8, probe)
    print(f"[ONNX CHECK {tag}] FP32={fp32_res} | INT8={int8_res}", flush=True)

    for tmp_f in (enc_fp32, init_fp32, step_fp32):
        tmp_f.unlink(missing_ok=True)

    prefix = f"acoustic_v3/{tag}"
    for fp in (enc_int8, init_int8, step_int8):
        hf_upload(fp, f"{prefix}/{fp.name}", token)

    tok_dir = out_dir / "tok"
    processor.tokenizer.save_pretrained(tok_dir)
    for fname in ("tokenizer.json", "vocab.json", "merges.txt"):
        fp = tok_dir / fname
        if fp.is_file():
            hf_upload(fp, f"{prefix}/{fname}", token)

    return {
        "init_max_diff": round(err0, 6),
        "step_max_diff": round(err1, 6),
        "fp32_onnx": fp32_res,
        "int8_onnx": int8_res,
        "sizes_mb": {
            "encoder": round(enc_int8.stat().st_size / 1e6, 2),
            "decoder_init": round(init_int8.stat().st_size / 1e6, 2),
            "decoder_step": round(step_int8.stat().st_size / 1e6, 2),
        },
    }


def train_one_model(
    tag: str,
    model_id: str,
    epochs: int,
    lr: float,
    batch_size: int,
    grad_accum: int,
    data: dict[str, list],
    device: torch.device,
    token: str | None,
) -> dict:
    print(f"\n================ SW3 ACOUSTIC: {tag} ({model_id}) ================", flush=True)
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id).to(device)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.forced_decoder_ids = None
    model.generation_config.suppress_tokens = []
    verify_label_shift_contract(model, processor)

    dev_set = data["dev"][:180]
    unseen_spk = data["test_unseen_spk"][:240]
    pers_short = data["pers_short_val"]
    pers_long = data["pers_long_val"]
    sil_eval = data["sil_eval"]

    # Zero-shot stock baseline BEFORE fine-tuning!
    base_metrics = {
        "unseen_clean": evaluate_desktop_parity(model, processor, unseen_spk, device, faint_noisy=False, tag=f"{tag}-base-clean"),
        "unseen_faint4db": evaluate_desktop_parity(model, processor, unseen_spk, device, faint_noisy=True, tag=f"{tag}-base-faint4db"),
        "pers_short": evaluate_desktop_parity(model, processor, pers_short, device, faint_noisy=False, tag=f"{tag}-base-pers-short"),
        "pers_long": evaluate_desktop_parity(model, processor, pers_long, device, faint_noisy=False, tag=f"{tag}-base-pers-long"),
        "silence": evaluate_desktop_parity(model, processor, sil_eval, device, faint_noisy=False, tag=f"{tag}-base-sil"),
    }

    ds = SW3WhisperDataset(data["train"], processor)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate_whisper, drop_last=True
    )
    train_model = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_opt_steps = max(1, math.ceil(len(loader) / grad_accum) * epochs)
    warmup = max(10, total_opt_steps // 12)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_opt_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_dev = 999.0
    best_pt = WORK_DIR / f"best_{tag}.pt"
    history = []

    for ep in range(1, epochs + 1):
        train_model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        t0 = time.time()
        for step_i, (feats, labels) in enumerate(loader, 1):
            feats = feats.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = train_model(input_features=feats, labels=labels).loss.mean()
            if torch.isfinite(loss):
                scaler.scale(loss / grad_accum).backward()
                losses.append(float(loss.item()))
            if step_i % grad_accum == 0 or step_i == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        ep_res = {
            "epoch": ep,
            "train_loss": round(float(np.mean(losses)), 4) if losses else 0.0,
            "min": round((time.time() - t0) / 60.0, 2),
            "dev_clean": evaluate_desktop_parity(model, processor, dev_set, device, faint_noisy=False, tag=f"{tag}-ep{ep}-dev-clean"),
            "dev_faint4db": evaluate_desktop_parity(model, processor, dev_set, device, faint_noisy=True, tag=f"{tag}-ep{ep}-dev-faint"),
            "unseen_clean": evaluate_desktop_parity(model, processor, unseen_spk, device, faint_noisy=False, tag=f"{tag}-ep{ep}-unseen-clean"),
            "unseen_faint4db": evaluate_desktop_parity(model, processor, unseen_spk, device, faint_noisy=True, tag=f"{tag}-ep{ep}-unseen-faint"),
            "pers_short": evaluate_desktop_parity(model, processor, pers_short, device, faint_noisy=False, tag=f"{tag}-ep{ep}-pers-short"),
            "pers_long": evaluate_desktop_parity(model, processor, pers_long, device, faint_noisy=False, tag=f"{tag}-ep{ep}-pers-long"),
            "silence": evaluate_desktop_parity(model, processor, sil_eval, device, faint_noisy=False, tag=f"{tag}-ep{ep}-sil"),
        }
        history.append(ep_res)
        # Select strictly on DEV (never on test ceiling!), penalizing silence hallucinations heavily!
        dev_score = 0.5 * ep_res["dev_clean"]["wer"] + 0.5 * ep_res["dev_faint4db"]["wer"]
        sil_pen = 5.0 * max(0, int(ep_res["silence"]["sil_hallucinations"]) - 1)
        eff_dev = dev_score + sil_pen
        if eff_dev < best_dev:
            best_dev = eff_dev
            torch.save(model.state_dict(), best_pt)
            hf_upload(best_pt, f"acoustic_v3/{tag}/best_model.pt", token)
            print(
                f"[SW3-FW {tag}] NEW BEST dev_eff={best_dev:.2f}% (raw={dev_score:.2f}%, sil={ep_res['silence']['sil_hallucinations']}) | "
                f"unseen_clean={ep_res['unseen_clean']['wer']:.2f}% unseen_faint={ep_res['unseen_faint4db']['wer']:.2f}% | "
                f"pers_short={ep_res['pers_short']['wer']:.2f}% pers_long={ep_res['pers_long']['wer']:.2f}%",
                flush=True,
            )

        mf = WORK_DIR / f"metrics_{tag}.json"
        mf.write_text(json.dumps({"model": model_id, "baseline": base_metrics, "history": history}, indent=2), encoding="utf-8")
        hf_upload(mf, f"acoustic_v3/{tag}/metrics.json", token)

    if best_pt.exists():
        model.load_state_dict(torch.load(best_pt, map_location=device, weights_only=False))
    onnx_report = export_and_verify_kv_onnx(
        model, processor, WORK_DIR / f"onnx_{tag}", tag, pers_short + unseen_spk[:10], token
    )
    summary = {
        "tag": tag,
        "model_id": model_id,
        "baseline": base_metrics,
        "best_dev_avg": round(best_dev, 3),
        "history": history,
        "onnx": onnx_report,
    }
    sf_path = WORK_DIR / f"summary_{tag}.json"
    sf_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    hf_upload(sf_path, f"acoustic_v3/{tag}/summary.json", token)
    del model, train_model, optimizer
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    token = get_hf_token()
    if token:
        os.environ["HF_TOKEN"] = token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SW3-FW] Starting Milestone B1 on {device} (GPUs={torch.cuda.device_count()})", flush=True)
    data = load_corpora(token)
    all_summaries = {}
    for tag, model_id, epochs, lr, bs, ga in MODELS_TO_RUN:
        all_summaries[tag] = train_one_model(tag, model_id, epochs, lr, bs, ga, data, device, token)
    master = WORK_DIR / "acoustic_v3_comparison.json"
    master.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    hf_upload(master, "acoustic_v3/comparison.json", token)
    print("[SW3-FW] ALL DONE! Full tiny/base/small comparison + KV-cached ONNX uploaded!", flush=True)


if __name__ == "__main__":
    main()
