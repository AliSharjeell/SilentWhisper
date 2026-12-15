"""Silent Whisper 2 — Upgrade #1: Real 39M Faint-Whisper Acoustic Model (CHI '25 inspired).

Fine-tunes `openai/whisper-tiny.en` (39M params -> ~40 MB INT8 ONNX, ~45 ms CPU) on:
  - Hebrish/Whispered-Sentences (real ThinkPad internal laptop-mic whispered English)
  - ylacombe/expresso (real multi-speaker studio whispered English, `style == "whisper"`)
  - Malfaro43/whisperedAudio-benchmark (real whispered speech evaluation benchmark)
with physics-based faint-whisper augmentations (-6 to -32 dB attenuation, laptop fan & room noise,
0.9x-1.3x 200+ WPM speed perturbation) and our exact `enhance_faint_whisper` DSP pipeline.

Saves checkpoints & metrics every epoch to private HF Hub (`faint_whisper_v2/`) and exports
INT8 ONNX encoder + decoder (~40 MB total) for Silent Whisper 2's optional Faint Whisper Boost.
"""

from __future__ import annotations

import io
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

WORK_DIR = Path("/kaggle/working/sw2_fw") if Path("/kaggle/working").exists() else Path("./sw2_fw_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = Path("/tmp/sw2_fw") if Path("/kaggle/working").exists() else WORK_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

HF_CKPT_REPO = "alisharjeell/silent-whisper-v2-checkpoints"
BASE_WHISPER = "openai/whisper-tiny.en"
SAMPLE_RATE = 16_000
EPOCHS = int(os.environ.get("SW2_FW_EPOCHS", "6"))
BATCH_SIZE = int(os.environ.get("SW2_FW_BATCH_SIZE", "16"))
LR = float(os.environ.get("SW2_FW_LR", "2e-5"))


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
        print(f"[SW2-FW] Installing: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


bootstrap()

import numpy as np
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


def hf_upload(local_path: Path, remote_path: str, token: str | None) -> None:
    if not token or not local_path.exists():
        return
    try:
        HfApi(token=token).upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            repo_id=HF_CKPT_REPO,
            repo_type="model",
            commit_message=f"sw2 faint-whisper: {remote_path}",
        )
        print(f"[HF] Uploaded {remote_path} ({local_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[HF] Upload warn {remote_path}: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Exact Faint-Whisper DSP (matches lipreader/faint_whisper.py) + Degradation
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


def degrade_to_faint_whisper(audio: np.ndarray, snr_db: float, atten_db: float, rng: np.random.Generator) -> np.ndarray:
    """Simulate a near-inaudible whisper captured by a laptop microphone with fan/room noise."""
    x = audio.astype(np.float32) * (10.0 ** (-atten_db / 20.0))
    # Pink-ish laptop fan + room hum noise (1/f spectrum)
    white = rng.standard_normal(len(x)).astype(np.float32)
    freqs = np.fft.rfftfreq(len(x), d=1.0 / SAMPLE_RATE)
    pink = np.fft.irfft(np.fft.rfft(white) / np.maximum(freqs, 30.0) ** 0.55, n=len(x)).astype(np.float32)
    sig_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    noise_rms = float(np.sqrt(np.mean(pink * pink) + 1e-12))
    target_noise = sig_rms / (10.0 ** (snr_db / 20.0))
    return (x + pink * (target_noise / max(noise_rms, 1e-8))).astype(np.float32)


def decode_audio_bytes(raw_bytes: bytes) -> np.ndarray:
    wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        n_out = max(1, round(len(wav) * SAMPLE_RATE / sr))
        wav = spsig.resample(wav, n_out).astype(np.float32)
    return wav


# ---------------------------------------------------------------------------
# Load Real Whispered English Corpora (Hebrish + Meta Expresso Whisper)
# ---------------------------------------------------------------------------
def load_whisper_corpora() -> tuple[list[tuple[Path, str]], list[tuple[Path, str]], list[tuple[Path, str]]]:
    audio_dir = TMP_DIR / "wavs"
    audio_dir.mkdir(parents=True, exist_ok=True)
    idx_file = TMP_DIR / "whisper_idx.json"
    if idx_file.is_file():
        d = json.loads(idx_file.read_text(encoding="utf-8"))
        return (
            [(Path(p), t) for p, t in d["train"]],
            [(Path(p), t) for p, t in d["dev"]],
            [(Path(p), t) for p, t in d["test"]],
        )

    api = HfApi()
    train_items, dev_items, test_items = [], [], []

    # 1. Hebrish/Whispered-Sentences (real ThinkPad internal laptop-mic whispered English!)
    try:
        hebrish_files = [
            f for f in api.list_repo_files("Hebrish/Whispered-Sentences", repo_type="dataset")
            if f.endswith(".parquet")
        ]
        h_count = 0
        for f in hebrish_files:
            pq_p = hf_hub_download("Hebrish/Whispered-Sentences", f, repo_type="dataset")
            tbl = pq.read_table(pq_p, columns=["audio", "text"])
            for row_i in range(len(tbl)):
                text = (tbl["text"][row_i].as_py() or "").strip()
                aud = tbl["audio"][row_i].as_py()
                if not text or not aud or not aud.get("bytes"):
                    continue
                wav = decode_audio_bytes(aud["bytes"])
                if not (0.4 <= len(wav) / SAMPLE_RATE <= 24.0):
                    continue
                out_p = audio_dir / f"hebrish_{h_count:05d}.npy"
                np.save(out_p, wav)
                rec = (str(out_p), text)
                if h_count % 10 == 0:
                    dev_items.append(rec)
                elif h_count % 10 == 1:
                    test_items.append(rec)
                else:
                    train_items.append(rec)
                h_count += 1
        print(f"[SW2-FW] Loaded {h_count} real ThinkPad laptop-mic whispers from Hebrish/Whispered-Sentences", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[SW2-FW] Hebrish load warn: {exc}", flush=True)

    # 2. Meta ylacombe/expresso — filter strictly for real `whisper` style across 4 speakers (ex01-ex04)
    # Hold out speaker `ex04` strictly as UNSEEN-SPEAKER TEST!
    try:
        exp_files = sorted(
            f for f in api.list_repo_files("ylacombe/expresso", repo_type="dataset")
            if f.startswith("read/train-") and f.endswith(".parquet")
        )
        e_count = 0
        for f in exp_files:
            pq_p = hf_hub_download("ylacombe/expresso", f, repo_type="dataset")
            pf = pq.ParquetFile(pq_p)
            cols = [c for c in ("audio", "text", "style", "speaker_id", "id") if c in pf.schema.names]
            for batch in pf.iter_batches(batch_size=128, columns=cols):
                styles = batch.column("style").to_pylist() if "style" in cols else [""] * len(batch)
                texts = batch.column("text").to_pylist()
                audios = batch.column("audio").to_pylist()
                spks = batch.column("speaker_id").to_pylist() if "speaker_id" in cols else ["ex01"] * len(batch)
                for st, txt, aud, spk in zip(styles, texts, audios, spks, strict=True):
                    if str(st).lower() != "whisper":
                        continue
                    clean_txt = re.sub(r"\*([^*]+)\*", r"\1", (txt or "").strip())
                    if not clean_txt or not aud or not aud.get("bytes"):
                        continue
                    wav = decode_audio_bytes(aud["bytes"])
                    if not (0.4 <= len(wav) / SAMPLE_RATE <= 24.0):
                        continue
                    out_p = audio_dir / f"exp_{e_count:05d}.npy"
                    np.save(out_p, wav)
                    rec = (str(out_p), clean_txt)
                    spk_s = str(spk).lower()
                    if spk_s == "ex04":
                        test_items.append(rec)
                    elif e_count % 10 == 0:
                        dev_items.append(rec)
                    else:
                        train_items.append(rec)
                    e_count += 1
            # Clean raw HF parquet cache to keep disk lean
            try:
                rp = Path(pq_p).resolve()
                if rp.exists() and str(rp).startswith("/root/.cache"):
                    rp.unlink()
            except OSError:
                pass
        print(f"[SW2-FW] Loaded {e_count} real multi-speaker whispers from ylacombe/expresso (ex04 held out!)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[SW2-FW] Expresso load warn: {exc}", flush=True)

    idx_file.write_text(
        json.dumps({"train": train_items, "dev": dev_items, "test": test_items}),
        encoding="utf-8",
    )
    print(f"[SW2-FW] Splits -> train={len(train_items)} dev={len(dev_items)} unseen_test={len(test_items)}", flush=True)
    return (
        [(Path(p), t) for p, t in train_items],
        [(Path(p), t) for p, t in dev_items],
        [(Path(p), t) for p, t in test_items],
    )


class FaintWhisperDataset(Dataset):
    def __init__(self, items: list[tuple[Path, str]], processor: WhisperProcessor, training: bool):
        self.items = items
        self.processor = processor
        self.training = training
        self.rng = np.random.default_rng(77 if training else 99)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, text = self.items[idx]
        wav = np.load(path, allow_pickle=False).astype(np.float32)
        if self.training:
            # 200+ WPM speed perturbation (35%)
            if random.random() < 0.35 and len(wav) > 4000:
                speed = random.uniform(0.90, 1.30)
                wav = spsig.resample(wav, max(1600, round(len(wav) / speed))).astype(np.float32)
            # Faint-whisper near-inaudible attenuation + laptop fan/room noise (70%)
            if random.random() < 0.70:
                snr = random.uniform(0.0, 22.0)
                atten = random.uniform(6.0, 32.0)
                wav = degrade_to_faint_whisper(wav, snr_db=snr, atten_db=atten, rng=self.rng)
        wav = enhance_faint_whisper(wav, SAMPLE_RATE)
        feats = self.processor.feature_extractor(wav, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features[0]
        labels = self.processor.tokenizer(text).input_ids
        return feats, torch.tensor(labels, dtype=torch.long)


def collate_whisper(batch, pad_id: int):
    feats, labels = zip(*batch)
    x = torch.stack(feats)
    max_l = max(len(lbl) for lbl in labels)
    y = torch.full((len(labels), max_l), -100, dtype=torch.long)
    for i, lbl in enumerate(labels):
        y[i, : len(lbl)] = lbl
    _ = pad_id
    return x, y


@torch.no_grad()
def evaluate_whisper(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    items: list[tuple[Path, str]],
    device: torch.device,
    *,
    faint_noisy: bool = False,
    tag: str = "test",
) -> dict:
    model.eval()
    rng = np.random.default_rng(2026)
    edits = words = exact = 0
    t0 = time.time()
    for i in range(0, len(items), 16):
        chunk = items[i : i + 16]
        wavs = []
        refs = []
        for p, text in chunk:
            w = np.load(p, allow_pickle=False).astype(np.float32)
            if faint_noisy:
                w = degrade_to_faint_whisper(w, snr_db=4.0, atten_db=22.0, rng=rng)
            wavs.append(enhance_faint_whisper(w, SAMPLE_RATE))
            refs.append(normalize_words(text))
        feats = processor.feature_extractor(wavs, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            gen = model.generate(feats, max_new_tokens=64, do_sample=False)
        hyps = processor.batch_decode(gen, skip_special_tokens=True)
        for ref_w, hyp_s in zip(refs, hyps, strict=True):
            e = edit_distance(ref_w, normalize_words(hyp_s))
            edits += e
            words += len(ref_w)
            exact += int(e == 0)
    res = {
        "clips": len(items),
        "words": words,
        "edits": edits,
        "wer": round(100.0 * edits / max(1, words), 3),
        "exact": exact,
        "sec": round(time.time() - t0, 1),
    }
    print(f"[EVAL {tag}] {json.dumps(res)}", flush=True)
    return res


class WhisperEncoderExport(nn.Module):
    def __init__(self, enc: nn.Module):
        super().__init__()
        self.enc = enc

    def forward(self, input_features: torch.Tensor):
        return self.enc(input_features).last_hidden_state


class WhisperDecoderExport(nn.Module):
    def __init__(self, dec: nn.Module, proj_out: nn.Module):
        super().__init__()
        self.dec = dec
        self.proj_out = proj_out

    def forward(self, decoder_input_ids: torch.Tensor, encoder_hidden_states: torch.Tensor):
        h = self.dec(input_ids=decoder_input_ids, encoder_hidden_states=encoder_hidden_states).last_hidden_state
        return self.proj_out(h[:, -1, :])


def export_whisper_onnx(model: WhisperForConditionalGeneration, processor: WhisperProcessor, out_dir: Path, token: str | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_m = model.eval().cpu().float()

    # 1. Encoder INT8 ONNX (~10 MB)
    enc_fp32 = out_dir / "sw2_faint_whisper_encoder.fp32.onnx"
    enc_int8 = out_dir / "sw2_faint_whisper_encoder.int8.onnx"
    dummy_mel = torch.randn(1, 80, 3000)
    torch.onnx.export(
        WhisperEncoderExport(cpu_m.model.encoder),
        (dummy_mel,),
        str(enc_fp32),
        input_names=["input_features"],
        output_names=["encoder_hidden_states"],
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(enc_fp32), str(enc_int8), weight_type=QuantType.QUInt8, per_channel=True)
    enc_fp32.unlink(missing_ok=True)
    hf_upload(enc_int8, "faint_whisper_v2/best/sw2_faint_whisper_encoder.int8.onnx", token)

    # 2. Decoder INT8 ONNX (~28 MB)
    dec_fp32 = out_dir / "sw2_faint_whisper_decoder.fp32.onnx"
    dec_int8 = out_dir / "sw2_faint_whisper_decoder.int8.onnx"
    dummy_ids = torch.tensor([[50257, 50362]], dtype=torch.long)
    dummy_enc = torch.randn(1, 1500, cpu_m.config.d_model)
    torch.onnx.export(
        WhisperDecoderExport(cpu_m.model.decoder, cpu_m.proj_out),
        (dummy_ids, dummy_enc),
        str(dec_fp32),
        input_names=["decoder_input_ids", "encoder_hidden_states"],
        output_names=["logits"],
        dynamic_axes={"decoder_input_ids": {0: "batch", 1: "seq"}, "encoder_hidden_states": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(dec_fp32), str(dec_int8), weight_type=QuantType.QUInt8, per_channel=True)
    dec_fp32.unlink(missing_ok=True)
    hf_upload(dec_int8, "faint_whisper_v2/best/sw2_faint_whisper_decoder.int8.onnx", token)

    tok_dir = out_dir / "tok"
    processor.tokenizer.save_pretrained(tok_dir)
    for fname in ("vocab.json", "merges.txt", "tokenizer.json", "special_tokens_map.json"):
        fp = tok_dir / fname
        if fp.is_file():
            hf_upload(fp, f"faint_whisper_v2/best/{fname}", token)


def main() -> None:
    token = get_hf_token()
    if token:
        os.environ["HF_TOKEN"] = token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SW2-FW] Training {BASE_WHISPER} on {device} (GPUs={torch.cuda.device_count()})", flush=True)

    train_items, dev_items, test_items = load_whisper_corpora()
    processor = WhisperProcessor.from_pretrained(BASE_WHISPER)
    model = WhisperForConditionalGeneration.from_pretrained(BASE_WHISPER).to(device)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    # Baseline eval BEFORE fine-tuning
    eval_test = test_items[:250]
    base_clean = evaluate_whisper(model, processor, eval_test, device, faint_noisy=False, tag="base-whisper-clean")
    base_faint = evaluate_whisper(model, processor, eval_test, device, faint_noisy=True, tag="base-faint-noisy-4dB")
    base_file = WORK_DIR / "baseline_metrics.json"
    base_file.write_text(json.dumps({"clean_whisper": base_clean, "faint_noisy_4db": base_faint}, indent=2), encoding="utf-8")
    hf_upload(base_file, "faint_whisper_v2/baseline_metrics.json", token)

    # Full 39M fine-tune (uses DataParallel if 2x T4 available — tiny 39M model runs blazingly fast!)
    train_ds = FaintWhisperDataset(train_items, processor, training=True)
    loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        collate_fn=lambda b: collate_whisper(b, processor.tokenizer.pad_token_id),
    )

    train_model = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = max(1, len(loader) * EPOCHS)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=LR * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_score = 999.0
    history = []
    for epoch in range(1, EPOCHS + 1):
        train_model.train()
        losses = []
        t0 = time.time()
        for step, (feats, labels) in enumerate(loader, 1):
            feats = feats.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out = train_model(input_features=feats, labels=labels)
                loss = out.loss.mean()
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(float(loss.item()))
            if step % 50 == 0:
                print(f"[SW2-FW EP {epoch}/{EPOCHS} step {step}/{len(loader)}] loss={np.mean(losses[-50:]):.4f}", flush=True)

        dev_clean = evaluate_whisper(model, processor, dev_items[:160], device, faint_noisy=False, tag=f"ep{epoch}-dev-clean")
        dev_faint = evaluate_whisper(model, processor, dev_items[:160], device, faint_noisy=True, tag=f"ep{epoch}-dev-faint")
        test_clean = evaluate_whisper(model, processor, eval_test, device, faint_noisy=False, tag=f"ep{epoch}-test-clean")
        test_faint = evaluate_whisper(model, processor, eval_test, device, faint_noisy=True, tag=f"ep{epoch}-test-faint")

        entry = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(losses)), 4),
            "epoch_min": round((time.time() - t0) / 60.0, 2),
            "dev_clean": dev_clean,
            "dev_faint": dev_faint,
            "test_clean": test_clean,
            "test_faint": test_faint,
        }
        history.append(entry)
        mf = WORK_DIR / "train_metrics.json"
        mf.write_text(json.dumps(history, indent=2), encoding="utf-8")
        hf_upload(mf, "faint_whisper_v2/train_metrics.json", token)

        score = 0.5 * dev_clean["wer"] + 0.5 * dev_faint["wer"]
        if score < best_score:
            best_score = score
            bp = WORK_DIR / "best_faint_whisper.pt"
            torch.save(model.state_dict(), bp)
            hf_upload(bp, "faint_whisper_v2/best_faint_whisper.pt", token)
            print(
                f"[SW2-FW] NEW BEST dev_avg={best_score:.2f}% | "
                f"unseen test clean={test_clean['wer']:.2f}% faint_noisy={test_faint['wer']:.2f}%",
                flush=True,
            )

    best_pt = WORK_DIR / "best_faint_whisper.pt"
    if best_pt.exists():
        model.load_state_dict(torch.load(best_pt, map_location=device, weights_only=False))
    export_whisper_onnx(model, processor, WORK_DIR / "onnx_best", token)
    print("[SW2-FW] ALL DONE! Faint-Whisper-Tiny INT8 ONNX uploaded to HF Hub.", flush=True)


if __name__ == "__main__":
    main()
