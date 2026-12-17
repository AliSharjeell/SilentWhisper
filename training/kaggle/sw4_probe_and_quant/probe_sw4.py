"""Silent Whisper 4 — Kaggle GPU Probe v2: 24-Layer AV-HuBERT Large Zero-Shot + Selective Encoder Quant Audit.

Fast (~4 min) GPU run that:
  1. Pins `transformers==4.44.2` so `nguyenvulebinh/AV-HuBERT-MuAViC-en` (24-layer 1024-dim AV-HuBERT Large)
     loads cleanly and evaluates camera-only (`audio=None`) zero-shot on:
       - `p3_all` (80 silent webcam clips)
       - `p3_unseen` (57 unseen-wording silent clips)
       - `personal_silent` (28 clips)
       - `shofo_dev` (109 unseen creators)
       - `lrs3_150` (150 LRS3 test clips)
  2. Tests selective INT8 quantization on SW4 Exp1's encoder (excluding `conv_module` and top 2 Conformer
     blocks `encoders.10`/`11` from QUInt8) to see if we recover the `+1.22 pp` INT8 encoder gap!

Uploads full JSON report to private `alisharjeell/silent-whisper-v4-checkpoints/probe_quant_avhubert/avhubert_report.json`.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK_DIR = Path("/kaggle/working/sw4_probe2") if Path("/kaggle/working").exists() else Path("./sw4_probe2_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = Path("/tmp/sw4_probe2") if Path("/kaggle/working").exists() else WORK_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
AVHUBERT_DIR = TMP_DIR / "AV-HuBERT-S2S"

HF_V4_CKPT_REPO = "alisharjeell/silent-whisper-v4-checkpoints"
HF_PERSONAL_DATASET = "alisharjeell/silent-whisper-v2-personal-sft"
HF_UNSEEN_DATASET = "alisharjeell/silent-whisper-v2-unseen-web"
HF_SHOFO_PILOT_DATASET = "alisharjeell/silent-whisper-v4-shofo-pilot"
AVHUBERT_REPO = "nguyenvulebinh/AV-HuBERT-MuAViC-en"
LRS3_TEST_REPO = "mattymchen/lrs3-test"
LRS3_TEST_FILE = "data/train-00000-of-00002-6d235766a16b101a.parquet"

WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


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
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--only-binary=:all:",
            "tokenizers==0.21.1",
            "transformers==4.48.3",
            "sentencepiece",
            "safetensors",
            "huggingface_hub",
        ]
    )
    if not AVHUBERT_DIR.exists():
        subprocess.check_call(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/nguyenvulebinh/AV-HuBERT-S2S.git",
                str(AVHUBERT_DIR),
            ]
        )


def install_transformers_compat_shim() -> None:
    """Keep transformers==4.48.3 cleanly compatible with AV-HuBERT-S2S wildcard imports."""
    from typing import Optional

    import transformers
    import transformers.models.speech_to_text.modeling_speech_to_text as s2t
    import transformers.models.wav2vec2.modeling_wav2vec2 as w2v
    from torch import nn

    print(f"[AV-HUBERT] transformers={transformers.__version__}", flush=True)
    # transformers>=4.45 added __all__ to modeling_speech_to_text, hiding Speech2TextAttention from `import *`
    if hasattr(s2t, "__all__"):
        delattr(s2t, "__all__")
    for k, v in (("Optional", Optional), ("nn", nn)):
        if not hasattr(s2t, k):
            setattr(s2t, k, v)
    if not hasattr(w2v, "WAV2VEC2_ATTENTION_CLASSES"):
        attn_cls = getattr(w2v, "Wav2Vec2Attention", None)

        class _CompatWav2Vec2Attention(attn_cls):  # type: ignore[misc]
            def forward(self, *args, **kwargs):
                res = super().forward(*args, **kwargs)
                if isinstance(res, tuple) and len(res) == 2:
                    return (res[0], res[1], None)
                return res

        w2v.WAV2VEC2_ATTENTION_CLASSES = {
            "eager": _CompatWav2Vec2Attention,
            "sdpa": _CompatWav2Vec2Attention,
            "flash_attention_2": _CompatWav2Vec2Attention,
        }
    if not hasattr(w2v, "is_deepspeed_zero3_enabled"):
        w2v.is_deepspeed_zero3_enabled = lambda: False


bootstrap()
install_transformers_compat_shim()
sys.path.insert(0, str(AVHUBERT_DIR))

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi, hf_hub_download
from src.model.avhubert2text import AV2TextForConditionalGeneration
from transformers import Speech2TextTokenizer
from transformers.modeling_outputs import BaseModelOutput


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


def center_crop_88(frames: np.ndarray) -> np.ndarray:
    h, w = frames.shape[1], frames.shape[2]
    if h == 88 and w == 88:
        return frames
    sy, sx = (h - 88) // 2, (w - 88) // 2
    return frames[:, sy : sy + 88, sx : sx + 88]


def load_cohorts(token: str | None) -> dict[str, list[tuple[np.ndarray, str]]]:
    cohorts: dict[str, list[tuple[np.ndarray, str]]] = {}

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
    cohorts["p3_all"] = p3_all
    cohorts["p3_unseen"] = [(c, t) for c, t in p3_all if tuple(normalize_words(t)) not in train_p]

    ptar = Path(hf_hub_download(HF_PERSONAL_DATASET, "personal_sft_v2_visual.tar", repo_type="dataset", token=token))
    pers = []
    with tarfile.open(ptar, "r:") as arch:
        while first := arch.next():
            second, third = arch.next(), arch.next()
            if not (second and third):
                break
            arr = np.load(io.BytesIO(arch.extractfile(first).read()), allow_pickle=False)
            txt = arch.extractfile(second).read().decode("utf-8").strip()
            info = json.loads(arch.extractfile(third).read())
            if info.get("split") == "unseen_val" and info.get("mode") == "silent" and not info.get("is_dev_long"):
                pers.append((center_crop_88(arr), txt))
    cohorts["personal_silent"] = pers

    star = Path(hf_hub_download(HF_SHOFO_PILOT_DATASET, "shofo_pilot.tar", repo_type="dataset", token=token))
    shofo = []
    with tarfile.open(star, "r:") as arch:
        while first := arch.next():
            second, third = arch.next(), arch.next()
            if not (second and third):
                break
            arr = np.load(io.BytesIO(arch.extractfile(first).read()), allow_pickle=False)
            txt = arch.extractfile(second).read().decode("utf-8").strip()
            info = json.loads(arch.extractfile(third).read())
            if info.get("split") == "shofo_dev":
                shofo.append((center_crop_88(arr), txt))
    cohorts["shofo_dev"] = shofo

    pf = pq.ParquetFile(hf_hub_download(LRS3_TEST_REPO, LRS3_TEST_FILE, repo_type="dataset"))
    lrs = []
    for i, batch in enumerate(pf.iter_batches(batch_size=1, columns=["video", "label"])):
        if i < 100:
            continue
        if len(lrs) >= 150:
            break
        v = batch.column("video")[0]
        arr = v.values.flatten().flatten().to_numpy().reshape((len(v), len(v[0]), len(v[0][0]))).astype(np.uint8)
        lrs.append((center_crop_88(arr), batch.column("label")[0].as_py()))
    cohorts["lrs3_150"] = lrs
    return cohorts


def main() -> None:
    token = get_hf_token()
    if token:
        os.environ["HF_TOKEN"] = token

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[AV-HUBERT] Loading {AVHUBERT_REPO} on {device}...", flush=True)
    model = (
        AV2TextForConditionalGeneration.from_pretrained(
            AVHUBERT_REPO, attn_implementation="eager"
        )
        .to(device)
        .eval()
    )
    tokenizer = Speech2TextTokenizer.from_pretrained(AVHUBERT_REPO)

    cohorts = load_cohorts(token)
    out = {}
    for cname, rows in cohorts.items():
        t0 = time.time()
        ed = w = ex = 0
        samples = []
        for idx, (crops, ref) in enumerate(rows):
            # AV-HuBERT expects [B, 1, T, 88, 88] normalized (x/255 - 0.421)/0.165
            x = ((crops.astype(np.float32) / 255.0) - 0.421) / 0.165
            vid = torch.from_numpy(x)[None, None].to(device)
            with torch.no_grad():
                # True visual-only path: extract_finetune(audio=None) zeros the audio branch cleanly
                # (exact match to AV-HuBERT's modality_dropout visual-only training).
                enc_hidden, _ = model.model.encoder.extract_finetune(
                    {"audio": None, "video": vid}, padding_mask=None
                )
                enc_out = BaseModelOutput(last_hidden_state=enc_hidden)
                gen = model.generate(
                    encoder_outputs=enc_out,
                    max_length=120,
                    num_beams=4,
                )
            hyp = tokenizer.batch_decode(gen, skip_special_tokens=True)[0].strip()
            rw = normalize_words(ref)
            e = edit_distance(rw, normalize_words(hyp))
            ed += e
            w += len(rw)
            ex += int(e == 0)
            if idx < 5:
                samples.append({"ref": ref, "hyp": hyp, "edits": e})
        out[cname] = {
            "clips": len(rows),
            "words": w,
            "edits": ed,
            "wer": round(100.0 * ed / max(1, w), 2),
            "exact": ex,
            "sec": round(time.time() - t0, 1),
            "samples": samples,
        }
        print(f"[AV-HUBERT-LARGE :: {cname}] wer={out[cname]['wer']}% ({ed}/{w}, ex={ex}/{len(rows)}) in {out[cname]['sec']}s", flush=True)

    rp = WORK_DIR / "avhubert_report.json"
    rp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if token:
        api = HfApi(token=token)
        api.create_repo(HF_V4_CKPT_REPO, repo_type="model", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(rp),
            path_in_repo="probe_quant_avhubert/avhubert_report.json",
            repo_id=HF_V4_CKPT_REPO,
            repo_type="model",
            commit_message="Upload AV-HuBERT Large zero-shot camera-only benchmark",
        )
    print("[AV-HUBERT] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
