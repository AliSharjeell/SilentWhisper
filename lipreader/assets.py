"""Fetch pinned Auto-AVSR visual encoder and SmolLM2-360M English scorer from HuggingFace."""

import hashlib
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
_ENV_MODELS = os.environ.get("SILENT_WHISPER_MODELS_DIR")
MODELS = Path(_ENV_MODELS) if _ENV_MODELS else (ROOT / "models")

HF_REPO = "alisharjeell/silent-whisper-v1"

REVISION = "9359b251b8d9b8e2d63bada99013bb92eee3b087"
BASE = f"https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/{REVISION}"
FILES = {
    "tokens.json": (
        "97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c",
        "tokens.json",
        78_452,
    ),
    "lipread_ctc.int8.onnx": (
        "da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b",
        "lipread_ctc.int8.onnx",
        203_357_712,
    ),
}

SMOLLM_REV = "539c1088be2dcd673c39059d25a6bc4aec625504"
ENGLISH_BASE = f"https://huggingface.co/onnx-community/SmolLM2-360M-ONNX/resolve/{SMOLLM_REV}"
ENGLISH_FILES = {
    "config.json": (
        "fd4f239695b96cd99128f7e5c7fbffc3178b4544ee9e293d537eeaecbe611c59",
        "smollm2_config.json",
        816,
    ),
    "tokenizer.json": (
        "7d27c493c729a66ecefc837280b05d948b1ed50d130eebdbf911b1b36cf38ed7",
        "smollm2_tokenizer.json",
        3_522_656,
    ),
    "onnx/model_int8.onnx": (
        "bc1c046af0e3b48fb54398d49a671586ec15e21b809b98d4394370a3653664f2",
        "smollm2_360m_int8.onnx",
        363_115_149,
    ),
}

# Retained solely for paired benchmark comparisons against the prior DistilGPT2 release.
LEGACY_ENGLISH_BASE = (
    "https://huggingface.co/Xenova/distilgpt2/resolve/a41c10485c18a64b6606729b6a082330cbd8f49e"
)
LEGACY_ENGLISH_FILES = {
    "tokenizer.json": (
        "cda20b8ca044949aa07ac4078420c80d1a57139d5f9f33700e46fb2d891e7c66",
        "tokenizer.json",
        2_107_653,
    ),
    "onnx/decoder_model_quantized.onnx": (
        "1d3ab4d7e08ca9b8ea9a42dda13a05b7ff0f1b0c9bdc4f6eba27e7f0ceff8431",
        "decoder_model_quantized.onnx",
        83_502_375,
    ),
}

ProgressFn = Callable[[str, int, int], None]


def verify(path: Path, expected: str) -> bool:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def _spec(remote_name: str, entry: str | tuple[str, str, int]) -> tuple[str, str, int]:
    if isinstance(entry, str):
        return entry, Path(remote_name).name, 0
    return entry


def missing_bytes(directory: Path = MODELS) -> int:
    """Return total bytes still needed to run Silent Whisper locally."""
    total = 0
    for files in (FILES, ENGLISH_FILES):
        for remote_name, entry in files.items():
            digest, local_name, size = _spec(remote_name, entry)
            target = directory / local_name
            if not (
                target.is_file() and (size == 0 or target.stat().st_size == size)
            ) or not verify(target, digest):
                total += size
    return total


def models_ready(directory: Path = MODELS) -> bool:
    """Fast check whether all required v1 visual and English models are present."""
    for files in (FILES, ENGLISH_FILES):
        for remote_name, entry in files.items():
            _, local_name, size = _spec(remote_name, entry)
            target = directory / local_name
            if not (target.is_file() and (size == 0 or target.stat().st_size == size)):
                return False
    return True


def _download_one(
    url: str,
    target: Path,
    digest: str,
    label: str,
    done_before: int,
    grand_total: int,
    on_progress: ProgressFn | None,
) -> int:
    print(f"Downloading {label}", file=sys.stderr, flush=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as out:
        temp = Path(out.name)
    written = 0
    try:
        with urlopen(url, timeout=180) as src, temp.open("wb") as out:
            while block := src.read(1024 * 1024):
                out.write(block)
                written += len(block)
                if on_progress:
                    on_progress(label, done_before + written, grand_total)
        if not verify(temp, digest):
            raise ValueError(f"SHA-256 mismatch for {label}, retry setup")
        temp.replace(target)
        return written
    finally:
        temp.unlink(missing_ok=True)


def ensure_models(
    directory: Path = MODELS,
    *,
    english: bool = False,
    legacy: bool = False,
    on_progress: ProgressFn | None = None,
) -> None:
    if legacy:
        base, files = LEGACY_ENGLISH_BASE, LEGACY_ENGLISH_FILES
    elif english:
        base, files = ENGLISH_BASE, ENGLISH_FILES
    else:
        base, files = BASE, FILES
    directory.mkdir(exist_ok=True, parents=True)
    specs = [(remote, *_spec(remote, entry)) for remote, entry in files.items()]
    grand_total = sum(size for _, _, _, size in specs)
    done = 0
    for remote_name, digest, local_name, size in specs:
        target = directory / local_name
        if target.is_file() and verify(target, digest):
            done += size
            if on_progress:
                on_progress(local_name, done, grand_total)
            continue
        # Prefer the unified Silent Whisper HF mirror if configured, falling back to upstream pinned rev.
        mirror = os.environ.get("SILENT_WHISPER_HF_BASE")
        urls = (
            [f"{mirror}/{local_name}", f"{base}/{remote_name}"]
            if mirror
            else [f"{base}/{remote_name}"]
        )
        last_err = None
        for url in urls:
            try:
                _download_one(url, target, digest, local_name, done, grand_total, on_progress)
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001 - fall back to pinned upstream URL
                last_err = exc
        if last_err is not None:
            raise last_err
        done += size


def ensure_all_models(directory: Path = MODELS, on_progress: ProgressFn | None = None) -> None:
    """Download both visual and SmolLM2-360M English models with unified progress."""
    all_specs = [(BASE, FILES), (ENGLISH_BASE, ENGLISH_FILES)]
    grand_total = sum(size for _, files in all_specs for _, _, size in files.values())
    done = 0
    directory.mkdir(exist_ok=True, parents=True)
    mirror = f"https://huggingface.co/{HF_REPO}/resolve/main"
    for base, files in all_specs:
        for remote_name, (digest, local_name, size) in files.items():
            target = directory / local_name
            if target.is_file() and verify(target, digest):
                done += size
                if on_progress:
                    on_progress(local_name, done, grand_total)
                continue
            last_err = None
            for url in (f"{mirror}/{local_name}", f"{base}/{remote_name}"):
                try:
                    _download_one(url, target, digest, local_name, done, grand_total, on_progress)
                    last_err = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
            if last_err is not None:
                raise last_err
            done += size


if __name__ == "__main__":
    ensure_all_models()
