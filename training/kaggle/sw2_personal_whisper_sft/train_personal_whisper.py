"""Silent Whisper 2 — Personal Faint-Whisper-Tiny 39M SFT (Kaggle 2x T4).

Warm-starts from our already fine-tuned `faint_whisper_v2/best_faint_whisper.pt` and
fine-tunes at low LR (8e-6) on:
  - 141 real personal laptop-mic whispers across 33 sentences (upsampled 8x)
  - Hebrish/Whispered-Sentences (real ThinkPad internal laptop-mic whispers)
  - Meta ylacombe/expresso whisper subset (multi-speaker generalization anchor)

Evaluates EVERY epoch on 3 strictly unseen benchmarks:
  1. `personal_unseen_10`: 41 real laptop-mic whispers across 10 completely unseen sentences
  2. `unseen_speakers_clean`: Hebrish + Expresso ex04 unseen speakers (guardrail)
  3. `unseen_speakers_faint_4db`: Ultra-faint -22 dB / 4 dB SNR unseen speakers (guardrail)

Exports clean per-channel INT8 ONNX to `personal_fw_sft_v1/best/` on private HF Hub.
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

WORK_DIR = Path("/kaggle/working/sw2_pfw") if Path("/kaggle/working").exists() else Path("./sw2_pfw_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = Path("/tmp/sw2_pfw") if Path("/kaggle/working").exists() else WORK_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

HF_CKPT_REPO = "alisharjeell/silent-whisper-v2-checkpoints"
HF_PERSONAL_DATASET = "alisharjeell/silent-whisper-v2-personal-sft"
PREV_CKPT_PATH = "personal_fw_sft_v1/best_faint_whisper.pt"
BASE_WHISPER = "openai/whisper-tiny.en"
HF_PREFIX = "personal_fw_sft_v2"
SAMPLE_RATE = 16_000
EPOCHS = int(os.environ.get("SW2_PFW_EPOCHS", "5"))
BATCH_SIZE = int(os.environ.get("SW2_PFW_BS", "16"))
LR = float(os.environ.get("SW2_PFW_LR", "6e-6"))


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
            commit_message=f"sw2 personal-fw: {remote_path}",
        )
        print(f"[HF] Uploaded {remote_path} ({local_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[HF] Upload warn {remote_path}: {exc}", flush=True)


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
    x = audio.astype(np.float32) * (10.0 ** (-atten_db / 20.0))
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


def load_all_corpora(token: str | None):
    audio_dir = TMP_DIR / "wavs"
    audio_dir.mkdir(parents=True, exist_ok=True)
    idx_file = TMP_DIR / "pfw_idx.json"
    if idx_file.is_file():
        d = json.loads(idx_file.read_text(encoding="utf-8"))
        return (
            [(Path(p), t, src) for p, t, src in d["train"]],
            [(Path(p), t) for p, t in d["personal_val"]],
            [(Path(p), t) for p, t in d["unseen_test"]],
        )

    train_items, personal_val, unseen_test = [], [], []

    # 1. Personal SFT v2 real laptop-mic whispers (Pack 1+2 + Pack 3 2-line dev prompts!)
    atar = Path(hf_hub_download(HF_PERSONAL_DATASET, "personal_sft_v2_audio.tar", repo_type="dataset", token=token))
    p_tr = p_va = p_dev = 0
    with tarfile.open(atar, "r:") as arch:
        while first := arch.next():
            second, third = arch.next(), arch.next()
            if not (second and third):
                break
            wav = np.load(io.BytesIO(arch.extractfile(first).read()), allow_pickle=False).astype(np.float32)
            text = arch.extractfile(second).read().decode("utf-8").strip().lower()
            info = json.loads(arch.extractfile(third).read())
            out_p = audio_dir / f"pers_{first.name}"
            np.save(out_p, wav)
            if info.get("split") == "unseen_val":
                personal_val.append((str(out_p), text))
                p_va += 1
            else:
                mult = 16 if info.get("is_dev_long") else 6
                for _ in range(mult):
                    train_items.append((str(out_p), text, "personal"))
                p_tr += 1
                p_dev += int(bool(info.get("is_dev_long")))
    print(f"[PFW] Personal v2 whispers: train={p_tr} (dev_long={p_dev}), unseen_val={p_va}", flush=True)

    api = HfApi()
    # 2. Hebrish/Whispered-Sentences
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
                text = (tbl["text"][row_i].as_py() or "").strip().lower()
                aud = tbl["audio"][row_i].as_py()
                if not text or not aud or not aud.get("bytes"):
                    continue
                wav = decode_audio_bytes(aud["bytes"])
                if not (0.4 <= len(wav) / SAMPLE_RATE <= 24.0):
                    continue
                out_p = audio_dir / f"hebrish_{h_count:05d}.npy"
                np.save(out_p, wav)
                if h_count % 10 == 1:
                    unseen_test.append((str(out_p), text))
                else:
                    train_items.append((str(out_p), text, "anchor"))
                h_count += 1
        print(f"[PFW] Hebrish loaded={h_count}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[PFW] Hebrish warn: {exc}", flush=True)

    # 3. Meta ylacombe/expresso whisper anchor (ex04 held out strictly)
    try:
        exp_files = sorted(
            f for f in api.list_repo_files("ylacombe/expresso", repo_type="dataset")
            if f.startswith("read/train-") and f.endswith(".parquet")
        )
        e_count = 0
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
                    clean_txt = re.sub(r"\*([^*]+)\*", r"\1", (txt or "").strip()).lower()
                    if not clean_txt or not aud or not aud.get("bytes"):
                        continue
                    wav = decode_audio_bytes(aud["bytes"])
                    if not (0.4 <= len(wav) / SAMPLE_RATE <= 24.0):
                        continue
                    out_p = audio_dir / f"exp_{e_count:05d}.npy"
                    np.save(out_p, wav)
                    if str(spk).lower() == "ex04":
                        unseen_test.append((str(out_p), clean_txt))
                    else:
                        train_items.append((str(out_p), clean_txt, "anchor"))
                    e_count += 1
            try:
                rp = Path(pq_p).resolve()
                if rp.exists() and str(rp).startswith("/root/.cache"):
                    rp.unlink()
            except OSError:
                pass
        print(f"[PFW] Expresso whisper loaded={e_count}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[PFW] Expresso warn: {exc}", flush=True)

    idx_file.write_text(
        json.dumps({"train": train_items, "personal_val": personal_val, "unseen_test": unseen_test}),
        encoding="utf-8",
    )
    return (
        [(Path(p), t, src) for p, t, src in train_items],
        [(Path(p), t) for p, t in personal_val],
        [(Path(p), t) for p, t in unseen_test],
    )


class PersonalWhisperDataset(Dataset):
    def __init__(self, items: list[tuple[Path, str, str]], processor: WhisperProcessor):
        self.items = items
        self.processor = processor
        self.rng = np.random.default_rng(77)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, text, src = self.items[idx]
        wav = np.load(path, allow_pickle=False).astype(np.float32)
        if random.random() < 0.35 and len(wav) > 4000:
            speed = random.uniform(0.90, 1.25)
            wav = spsig.resample(wav, max(1600, round(len(wav) / speed))).astype(np.float32)
        if src == "personal":
            # Gentle real-mic gain/noise jitter (already real faint laptop whispers!)
            if random.random() < 0.50:
                wav = degrade_to_faint_whisper(wav, snr_db=random.uniform(6.0, 24.0), atten_db=random.uniform(0.0, 14.0), rng=self.rng)
        else:
            if random.random() < 0.65:
                wav = degrade_to_faint_whisper(wav, snr_db=random.uniform(2.0, 22.0), atten_db=random.uniform(6.0, 28.0), rng=self.rng)
        wav = enhance_faint_whisper(wav, SAMPLE_RATE)
        feats = self.processor.feature_extractor(wav, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features[0]
        # Clean lowercase punctuation-free labels matching SW 2 visual beams!
        clean_lbl = " ".join(normalize_words(text))
        labels = self.processor.tokenizer(clean_lbl).input_ids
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
def evaluate_whisper(model, processor, items, device, *, faint_noisy: bool = False, tag: str = "test") -> dict:
    model.eval()
    rng = np.random.default_rng(2026)
    edits = words = exact = 0
    t0 = time.time()
    for i in range(0, len(items), 16):
        chunk = items[i : i + 16]
        wavs, refs = [], []
        for p, text in chunk:
            w = np.load(p, allow_pickle=False).astype(np.float32)
            if faint_noisy:
                w = degrade_to_faint_whisper(w, snr_db=4.0, atten_db=22.0, rng=rng)
            wavs.append(enhance_faint_whisper(w, SAMPLE_RATE))
            refs.append(normalize_words(text))
        feats = processor.feature_extractor(wavs, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            gen = model.generate(feats, max_new_tokens=96, do_sample=False)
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


def export_whisper_onnx(model, processor, out_dir: Path, token: str | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_m = model.eval().cpu().float()

    enc_fp32 = out_dir / "sw2_faint_whisper_encoder.fp32.onnx"
    enc_int8 = out_dir / "sw2_faint_whisper_encoder.int8.onnx"
    torch.onnx.export(
        WhisperEncoderExport(cpu_m.model.encoder),
        (torch.randn(1, 80, 3000),),
        str(enc_fp32),
        input_names=["input_features"],
        output_names=["encoder_hidden_states"],
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(enc_fp32), str(enc_int8), weight_type=QuantType.QUInt8, per_channel=True)
    enc_fp32.unlink(missing_ok=True)
    hf_upload(enc_int8, f"{HF_PREFIX}/best/sw2_faint_whisper_encoder.int8.onnx", token)

    dec_fp32 = out_dir / "sw2_faint_whisper_decoder.fp32.onnx"
    dec_int8 = out_dir / "sw2_faint_whisper_decoder.int8.onnx"
    torch.onnx.export(
        WhisperDecoderExport(cpu_m.model.decoder, cpu_m.proj_out),
        (torch.tensor([[50257, 50362]], dtype=torch.long), torch.randn(1, 1500, cpu_m.config.d_model)),
        str(dec_fp32),
        input_names=["decoder_input_ids", "encoder_hidden_states"],
        output_names=["logits"],
        dynamic_axes={"decoder_input_ids": {0: "batch", 1: "seq"}, "encoder_hidden_states": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(dec_fp32), str(dec_int8), weight_type=QuantType.QUInt8, per_channel=True)
    dec_fp32.unlink(missing_ok=True)
    hf_upload(dec_int8, f"{HF_PREFIX}/best/sw2_faint_whisper_decoder.int8.onnx", token)


def main() -> None:
    token = get_hf_token()
    if token:
        os.environ["HF_TOKEN"] = token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_items, personal_val, unseen_test = load_all_corpora(token)
    processor = WhisperProcessor.from_pretrained(BASE_WHISPER)
    model = WhisperForConditionalGeneration.from_pretrained(BASE_WHISPER).to(device)
    prev_p = hf_hub_download(HF_CKPT_REPO, PREV_CKPT_PATH, repo_type="model", token=token)
    model.load_state_dict(torch.load(prev_p, map_location=device, weights_only=False))
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    print(f"[PFW] Warm-started from {PREV_CKPT_PATH}", flush=True)

    eval_unseen = unseen_test[:220]
    base_pers = evaluate_whisper(model, processor, personal_val, device, faint_noisy=False, tag="base-personal-unseen10")
    base_clean = evaluate_whisper(model, processor, eval_unseen, device, faint_noisy=False, tag="base-unseen-clean")
    base_faint = evaluate_whisper(model, processor, eval_unseen, device, faint_noisy=True, tag="base-unseen-faint4db")
    bf = WORK_DIR / "baseline_metrics.json"
    bf.write_text(
        json.dumps({"personal_unseen_10": base_pers, "unseen_clean": base_clean, "unseen_faint4db": base_faint}, indent=2),
        encoding="utf-8",
    )
    hf_upload(bf, f"{HF_PREFIX}/baseline_metrics.json", token)

    ds = PersonalWhisperDataset(train_items, processor)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate_whisper)
    train_model = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, len(loader) * EPOCHS), eta_min=LR * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_score = base_pers["wer"]
    unseen_ceiling = base_clean["wer"] + 2.5
    history = []
    for epoch in range(1, EPOCHS + 1):
        train_model.train()
        losses = []
        t0 = time.time()
        for feats, labels in loader:
            feats, labels = feats.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = train_model(input_features=feats, labels=labels).loss.mean()
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(float(loss.item()))

        p_res = evaluate_whisper(model, processor, personal_val, device, faint_noisy=False, tag=f"ep{epoch}-personal-unseen10")
        c_res = evaluate_whisper(model, processor, eval_unseen, device, faint_noisy=False, tag=f"ep{epoch}-unseen-clean")
        f_res = evaluate_whisper(model, processor, eval_unseen, device, faint_noisy=True, tag=f"ep{epoch}-unseen-faint4db")
        history.append({
            "epoch": epoch,
            "train_loss": round(float(np.mean(losses)), 4),
            "min": round((time.time() - t0) / 60.0, 2),
            "personal_unseen_10": p_res,
            "unseen_clean": c_res,
            "unseen_faint4db": f_res,
        })
        mf = WORK_DIR / "train_metrics.json"
        mf.write_text(json.dumps(history, indent=2), encoding="utf-8")
        hf_upload(mf, f"{HF_PREFIX}/train_metrics.json", token)
        if p_res["wer"] < best_score and c_res["wer"] <= unseen_ceiling:
            best_score = p_res["wer"]
            bp = WORK_DIR / "best_faint_whisper.pt"
            torch.save(model.state_dict(), bp)
            hf_upload(bp, f"{HF_PREFIX}/best_faint_whisper.pt", token)
            print(
                f"[PFW] NEW BEST personal_unseen_10={best_score:.2f}% | "
                f"unseen_clean={c_res['wer']:.2f}% | unseen_faint={f_res['wer']:.2f}%",
                flush=True,
            )

    bp = WORK_DIR / "best_faint_whisper.pt"
    if bp.exists():
        model.load_state_dict(torch.load(bp, map_location=device, weights_only=False))
        export_whisper_onnx(model, processor, WORK_DIR / "onnx_best", token)
        print("[PFW] ALL DONE! Improved personal Faint-Whisper ONNX uploaded to HF Hub.", flush=True)
    else:
        print("[PFW] Baseline remained best; no regression checkpoint exported.", flush=True)


if __name__ == "__main__":
    main()
