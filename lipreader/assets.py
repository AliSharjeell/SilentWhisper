"""Fetch pinned Silent Whisper 2 INT8 ONNX models (Visual Hybrid, Faint Whisper & SmolLM2-360M)."""

import hashlib
import os
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
_ENV_MODELS = os.environ.get("SILENT_WHISPER_MODELS_DIR")
MODELS = Path(_ENV_MODELS) if _ENV_MODELS else (ROOT / "models")

HF_REPO = "alisharjeell/silent-whisper-v2"
RANGE_WORKERS = 6
RANGE_THRESHOLD = 8 * 1024 * 1024
CHUNK_SIZE = 512 * 1024

FRIENDLY_NAMES = {
    "tokens.json": "Visual vocabulary",
    "sw2_encoder_ctc.int8.onnx": "SW 2 Visual Encoder (Conformer · 220 MB)",
    "sw2_decoder_attn.int8.onnx": "SW 2 Attention Decoder (6-Layer · 77 MB)",
    "sw2_faint_whisper_encoder.int8.onnx": "Faint-Whisper Encoder (10 MB)",
    "sw2_faint_whisper_decoder.int8.onnx": "Faint-Whisper Decoder (48 MB)",
    "faint_whisper_tokenizer.json": "Faint-Whisper tokenizer",
    "smollm2_config.json": "Language model config",
    "smollm2_tokenizer.json": "English tokenizer",
    "smollm2_360m_int8.onnx": "English language model (SmolLM2-360M · 346 MB)",
}

BASE = f"https://huggingface.co/{HF_REPO}/resolve/main"
FILES = {
    "tokens.json": (
        "97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c",
        "tokens.json",
        78_452,
    ),
    "sw2_encoder_ctc.int8.onnx": (
        "519c1a8be0cda9bd3a4efb2ee5c6505bb64e2d6dfa56ff412745b7f33e4777ef",
        "sw2_encoder_ctc.int8.onnx",
        230_736_856,
    ),
    "sw2_decoder_attn.int8.onnx": (
        "2980c411ce6310ac7696ea1bdc58296c4a4356f76ba2e83e3d4b6aed158910c1",
        "sw2_decoder_attn.int8.onnx",
        80_707_940,
    ),
    "sw2_faint_whisper_encoder.int8.onnx": (
        "e5315bf2e8c1e3402440e874e0156a0ee87881c6fc70fdffa5c1f3573b80c753",
        "sw2_faint_whisper_encoder.int8.onnx",
        10_147_533,
    ),
    "sw2_faint_whisper_decoder.int8.onnx": (
        "aeefdce168c2b497ce553a36c70fed6f655d0bc705d8322a8e4155f24b9769c5",
        "sw2_faint_whisper_decoder.int8.onnx",
        50_106_797,
    ),
    "faint_whisper_tokenizer.json": (
        "287537d5be89a39bd18e7e3875ad9900faa668493fb759392b8f52a492eca5db",
        "faint_whisper_tokenizer.json",
        3_855_707,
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


def _probe_range(url: str) -> tuple[str, int] | None:
    """Check whether the resolved URL supports HTTP byte ranges and return (final_url, size)."""
    try:
        req = Request(url, headers={"Range": "bytes=0-0", "User-Agent": "SilentWhisper/2.0"})
        with urlopen(req, timeout=20) as resp:
            if getattr(resp, "status", None) != 206:
                return None
            content_range = resp.headers.get("Content-Range", "")
            if "/" not in content_range:
                return None
            total = int(content_range.rsplit("/", 1)[1])
            final_url = resp.geturl() if hasattr(resp, "geturl") else url
            return final_url, total
    except Exception:  # noqa: BLE001 - fall back to single-stream download
        return None


def _download_ranged(
    url: str,
    temp: Path,
    total_size: int,
    label: str,
    done_before: int,
    grand_total: int,
    on_progress: ProgressFn | None,
    workers: int = RANGE_WORKERS,
) -> int:
    """Download a large file in parallel byte-range slices with per-slice retry."""
    # Pre-size file so each worker writes safely to its disjoint byte range.
    with temp.open("wb") as out:
        out.truncate(total_size)

    part_size = (total_size + workers - 1) // workers
    ranges = [
        (start, min(start + part_size - 1, total_size - 1))
        for start in range(0, total_size, part_size)
    ]

    lock = threading.Lock()
    downloaded = 0

    def fetch_slice(start: int, end: int) -> None:
        nonlocal downloaded
        last_err: Exception | None = None
        for attempt in range(3):
            cursor = start
            try:
                req = Request(
                    url,
                    headers={
                        "Range": f"bytes={cursor}-{end}",
                        "User-Agent": "SilentWhisper/2.0",
                    },
                )
                with urlopen(req, timeout=60) as src, temp.open("r+b") as out:
                    out.seek(cursor)
                    while block := src.read(CHUNK_SIZE):
                        remaining = end - cursor + 1
                        if remaining <= 0:
                            break
                        if len(block) > remaining:
                            block = block[:remaining]
                        out.write(block)
                        cursor += len(block)
                        with lock:
                            downloaded += len(block)
                            if on_progress:
                                on_progress(label, done_before + downloaded, grand_total)
                if cursor > end:
                    return
                raise OSError(f"Incomplete range {start}-{end} (stopped at {cursor})")
            except Exception as exc:  # noqa: BLE001 - retry transient range stream failures
                last_err = exc
                # Roll back partial slice progress before retrying cleanly from `start`.
                with lock:
                    downloaded -= cursor - start
                time.sleep(0.4 * (attempt + 1))
        if last_err is not None:
            raise last_err

    with ThreadPoolExecutor(max_workers=len(ranges), thread_name_prefix="hf-dl") as pool:
        futures = [pool.submit(fetch_slice, s, e) for s, e in ranges]
        for fut in futures:
            fut.result()
    return total_size


def _download_one(
    url: str,
    target: Path,
    digest: str,
    label: str,
    expected_size: int,
    done_before: int,
    grand_total: int,
    on_progress: ProgressFn | None,
) -> int:
    display = FRIENDLY_NAMES.get(label, label)
    print(f"Downloading {label}", file=sys.stderr, flush=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as out:
        temp = Path(out.name)
    written = 0
    try:
        probed = _probe_range(url) if expected_size >= RANGE_THRESHOLD else None
        if probed is not None and probed[1] >= RANGE_THRESHOLD:
            resolved_url, remote_size = probed
            written = _download_ranged(
                resolved_url,
                temp,
                remote_size,
                display,
                done_before,
                grand_total,
                on_progress,
            )
        else:
            with urlopen(url, timeout=180) as src, temp.open("wb") as out:
                while block := src.read(CHUNK_SIZE):
                    out.write(block)
                    written += len(block)
                    if on_progress:
                        on_progress(display, done_before + written, grand_total)
        if on_progress and expected_size >= RANGE_THRESHOLD:
            on_progress(f"Verifying {display}…", done_before + written, grand_total)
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
                on_progress(FRIENDLY_NAMES.get(local_name, local_name), done, grand_total)
            continue
        mirror = os.environ.get("SILENT_WHISPER_HF_BASE")
        urls = (
            [f"{mirror}/{local_name}", f"{base}/{remote_name}"]
            if mirror
            else [f"{base}/{remote_name}"]
        )
        last_err = None
        for url in urls:
            try:
                _download_one(url, target, digest, local_name, size, done, grand_total, on_progress)
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001 - fall back to pinned upstream URL
                last_err = exc
        if last_err is not None:
            raise last_err
        done += size


def ensure_all_models(directory: Path = MODELS, on_progress: ProgressFn | None = None) -> None:
    """Download both visual and SmolLM2-360M English models with multi-stream acceleration."""
    all_specs = [(BASE, FILES), (ENGLISH_BASE, ENGLISH_FILES)]
    flat = [
        (base, remote_name, *_spec(remote_name, entry))
        for base, files in all_specs
        for remote_name, entry in files.items()
    ]
    grand_total = sum(size for _, _, _, _, size in flat)
    done = 0
    directory.mkdir(exist_ok=True, parents=True)
    mirror = f"https://huggingface.co/{HF_REPO}/resolve/main"
    for base, remote_name, digest, local_name, size in flat:
        target = directory / local_name
        if target.is_file() and verify(target, digest):
            done += size
            if on_progress:
                on_progress(FRIENDLY_NAMES.get(local_name, local_name), done, grand_total)
            continue
        last_err = None
        for url in (f"{mirror}/{local_name}", f"{base}/{remote_name}"):
            try:
                _download_one(url, target, digest, local_name, size, done, grand_total, on_progress)
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        if last_err is not None:
            raise last_err
        done += size


if __name__ == "__main__":
    ensure_all_models()
