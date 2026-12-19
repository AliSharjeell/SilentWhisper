"""Fetch, verify, switch, and manage local Silent Whisper INT8 ONNX model bundles (v1, v2, v3 Flash, v3 Pro, v3.5)."""

from __future__ import annotations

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

HF_REPO_V1 = "alisharjeell/SilentWhisper1"
HF_REPO_V2 = "alisharjeell/SilentWhisper2"
HF_REPO_V3 = "alisharjeell/SilentWhisper3"
HF_REPO = "alisharjeell/SilentWhisper3.5"

DEFAULT_MODEL_ID = "sw35"
MODEL_IDS = ("sw35", "sw3-pro", "sw3-flash", "sw2", "sw1")

RANGE_WORKERS = 6
RANGE_THRESHOLD = 8 * 1024 * 1024
CHUNK_SIZE = 512 * 1024

BASE_V1 = f"https://huggingface.co/{HF_REPO_V1}/resolve/main"
BASE_V2 = f"https://huggingface.co/{HF_REPO_V2}/resolve/main"
BASE_V3 = f"https://huggingface.co/{HF_REPO_V3}/resolve/main"
BASE = f"https://huggingface.co/{HF_REPO}/resolve/main"

FRIENDLY_NAMES = {
    "sw35_encoder_ctc.int8.onnx": "SW 3.5 visual encoder",
    "sw35_decoder_attn.int8.onnx": "SW 3.5 attention decoder",
    "tokens.json": "Visual vocabulary",
    "lipread_ctc.int8.onnx": "SW 1 Visual Encoder (CTC · 194 MB)",
    "sw2_encoder_ctc.int8.onnx": "SW 2 Visual Encoder (Conformer · 220 MB)",
    "sw2_decoder_attn.int8.onnx": "SW 2 Attention Decoder (6-Layer · 77 MB)",
    "sw2_faint_whisper_encoder.int8.onnx": "SW 2 Faint-Whisper Encoder (10 MB)",
    "sw2_faint_whisper_decoder.int8.onnx": "SW 2 Faint-Whisper Decoder (48 MB)",
    "sw3_encoder_ctc.int8.onnx": "SW 3 Visual Encoder (Stage 1B · 220 MB)",
    "sw3_decoder_attn.int8.onnx": "SW 3 Attention Decoder (6-Layer · 77 MB)",
    "sw3_small_en_encoder.int8.onnx": "SW 3 Pro Acoustic Encoder (small.en · 88 MB)",
    "sw3_small_en_decoder_init.int8.onnx": "SW 3 Pro KV Decoder Prefill (186 MB)",
    "sw3_small_en_decoder_step.int8.onnx": "SW 3 Pro KV Decoder Step (172 MB)",
    "sw3_base_en_encoder.int8.onnx": "SW 3 Flash Acoustic Encoder (base.en · 22 MB)",
    "sw3_base_en_decoder_init.int8.onnx": "SW 3 Flash KV Decoder Prefill (76 MB)",
    "sw3_base_en_decoder_step.int8.onnx": "SW 3 Flash KV Decoder Step (73 MB)",
    "faint_whisper_tokenizer.json": "Faint-Whisper tokenizer",
    "smollm2_config.json": "Language model config",
    "smollm2_tokenizer.json": "English tokenizer",
    "smollm2_360m_int8.onnx": "English language model (SmolLM2-360M · 346 MB)",
}

_TOKENS_ENTRY = (
    "97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c",
    "tokens.json",
    78_452,
)
_FW_TOK_ENTRY = (
    "287537d5be89a39bd18e7e3875ad9900faa668493fb759392b8f52a492eca5db",
    "faint_whisper_tokenizer.json",
    3_855_707,
)

SW3_VISUAL_FILES = {
    "tokens.json": _TOKENS_ENTRY,
    "sw3_encoder_ctc.int8.onnx": (
        "5045740c5429a85ef3eecf940e1820b21b063b16297c9d2111650f1b030f3260",
        "sw3_encoder_ctc.int8.onnx",
        230_736_868,
    ),
    "sw3_decoder_attn.int8.onnx": (
        "73c85ca2f0d61b5da72c828e8901454d192432288e048c053cdba7ce3eb9cbd5",
        "sw3_decoder_attn.int8.onnx",
        80_707_935,
    ),
}

SW3_PRO_ACOUSTIC_FILES = {
    "sw3_small_en_encoder.int8.onnx": (
        "16e16dbfd7eee6997705d3e49514f82353143a98d230906542d6954a53d5eedc",
        "sw3_small_en_encoder.int8.onnx",
        92_623_598,
    ),
    "sw3_small_en_decoder_init.int8.onnx": (
        "203e7e7c102703272c162c5de596ebe162b60bd375bf544bfbc40a646b348c00",
        "sw3_small_en_decoder_init.int8.onnx",
        195_224_931,
    ),
    "sw3_small_en_decoder_step.int8.onnx": (
        "519a515ad84c72e73f4a9b0f0c5f89936cf14fc2a56f6cd7d80d42a06a47de58",
        "sw3_small_en_decoder_step.int8.onnx",
        180_792_045,
    ),
    "faint_whisper_tokenizer.json": _FW_TOK_ENTRY,
}

SW3_FLASH_ACOUSTIC_FILES = {
    "sw3_base_en_encoder.int8.onnx": (
        "d52e22d79bce2a2a291416e391f980f0d8b6d60f669d77a49a022f1875b89c72",
        "sw3_base_en_encoder.int8.onnx",
        23_274_709,
    ),
    "sw3_base_en_decoder_init.int8.onnx": (
        "4fbff23dab98ad26e6ca1e3309ff15c6ffbe1522322fe514a8039b2ee66f8b51",
        "sw3_base_en_decoder_init.int8.onnx",
        79_382_635,
    ),
    "sw3_base_en_decoder_step.int8.onnx": (
        "2f210623dfe88403bdc87cb777abde478882b974779e4156e1abfcdbef2c7fee",
        "sw3_base_en_decoder_step.int8.onnx",
        76_120_967,
    ),
    "faint_whisper_tokenizer.json": _FW_TOK_ENTRY,
}

SW2_FILES = {
    "tokens.json": _TOKENS_ENTRY,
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
    "faint_whisper_tokenizer.json": _FW_TOK_ENTRY,
}

SW1_FILES = {
    "tokens.json": _TOKENS_ENTRY,
    "lipread_ctc.int8.onnx": (
        "da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b",
        "lipread_ctc.int8.onnx",
        203_357_712,
    ),
}

# Only the two visual graphs differ from Pro. Reuse verified shared files.
SW35_VISUAL_FILES = {
    "tokens.json": _TOKENS_ENTRY,
    "sw35_encoder_ctc.int8.onnx": (
        "5f34a6b4a62e0f78b39715bd668197fda4577b6c571bcf534d1b2e65da348646",
        "sw35_encoder_ctc.int8.onnx", 328_697_338,
    ),
    "sw35_decoder_attn.int8.onnx": (
        "dea0c12f73329d2f07b6e3be0c63666518de1a692bcf95232a9dfbb5c55fe107",
        "sw35_decoder_attn.int8.onnx", 92_340_526,
    ),
}

FILES: dict[str, str | tuple[str, str, int]] = {
    **SW35_VISUAL_FILES,
    **SW3_PRO_ACOUSTIC_FILES,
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

MODEL_CATALOG: dict[str, dict] = {
    "sw35": {
        "id": "sw35",
        "name": "Silent Whisper 3.5",
        "shortName": "SW 3.5",
        "badge": "Recommended",
        "description": "Grid1 visual model with Pro whisper recognition",
        "repo": HF_REPO,
        "base": BASE,
        "files": FILES,
        "supports_faint_whisper": True,
    },
    "sw3-pro": {
        "id": "sw3-pro",
        "name": "Silent Whisper 3 Pro",
        "shortName": "SW 3 Pro",
        "badge": "Pro",
        "description": "Original 3 Pro visual and whisper models",
        "repo": HF_REPO_V3,
        "base": BASE_V3,
        "files": {**SW3_VISUAL_FILES, **SW3_PRO_ACOUSTIC_FILES},
        "supports_faint_whisper": True,
    },
    "sw3-flash": {
        "id": "sw3-flash",
        "name": "Silent Whisper 3 Flash",
        "shortName": "SW 3 Flash",
        "badge": "Fast <1s",
        "description": "Fastest SW 3 · 9.3% Whisper WER at 763 ms CPU",
        "repo": HF_REPO_V3,
        "base": BASE_V3,
        "files": {**SW3_VISUAL_FILES, **SW3_FLASH_ACOUSTIC_FILES},
        "supports_faint_whisper": True,
    },
    "sw2": {
        "id": "sw2",
        "name": "Silent Whisper 2",
        "shortName": "SW 2",
        "badge": "Legacy",
        "description": "v2 hybrid Conformer + Tiny Faint Whisper",
        "repo": HF_REPO_V2,
        "base": BASE_V2,
        "files": SW2_FILES,
        "supports_faint_whisper": True,
    },
    "sw1": {
        "id": "sw1",
        "name": "Silent Whisper 1",
        "shortName": "SW 1",
        "badge": "Classic",
        "description": "Original v1 camera-only CTC · lightest install",
        "repo": HF_REPO_V1,
        "base": BASE_V1,
        "files": SW1_FILES,
        "supports_faint_whisper": False,
    },
}

ProgressFn = Callable[[str, int, int], None]


def normalize_model_id(model_id: str | None) -> str:
    if model_id and model_id in MODEL_CATALOG:
        return model_id
    return DEFAULT_MODEL_ID


def model_display_name(model_id: str | None) -> str:
    return MODEL_CATALOG[normalize_model_id(model_id)]["name"]


def verify(path: Path, expected: str) -> bool:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def _spec(remote_name: str, entry: str | tuple[str, str, int]) -> tuple[str, str, int]:
    if isinstance(entry, str):
        return entry, Path(remote_name).name, 0
    return entry


def model_file_specs(model_id: str | None = None) -> list[tuple[str, str, str, str, int, str]]:
    """Return `(base, remote_name, digest, local_name, size, mirror_base)` for a full model bundle."""
    mid = normalize_model_id(model_id)
    entry_meta = MODEL_CATALOG[mid]
    mirror = BASE_V3 if mid == "sw35" else entry_meta["base"]
    specs: list[tuple[str, str, str, str, int, str]] = []
    for remote_name, entry in entry_meta["files"].items():
        digest, local_name, size = _spec(remote_name, entry)
        origin = entry_meta["base"] if remote_name.startswith("sw35_") else mirror
        specs.append((origin, remote_name, digest, local_name, size, origin))
    for remote_name, entry in ENGLISH_FILES.items():
        digest, local_name, size = _spec(remote_name, entry)
        specs.append((ENGLISH_BASE, remote_name, digest, local_name, size, mirror))
    return specs


def _file_present_fast(directory: Path, local_name: str, size: int) -> bool:
    target = directory / local_name
    return target.is_file() and (size == 0 or target.stat().st_size == size)


def missing_bytes(directory: Path = MODELS, model_id: str | None = None) -> int:
    """Return exact bytes still needed to run the requested Silent Whisper model locally."""
    total = 0
    for _base, _remote_name, digest, local_name, size, _mirror in model_file_specs(model_id):
        target = directory / local_name
        if not _file_present_fast(directory, local_name, size) or not verify(target, digest):
            total += size
    return total


def missing_bytes_fast(directory: Path = MODELS, model_id: str | None = None) -> int:
    """Fast size-check estimate of bytes still needed (avoids hashing gigabytes on every UI refresh)."""
    total = 0
    for _base, _remote_name, _digest, local_name, size, _mirror in model_file_specs(model_id):
        if not _file_present_fast(directory, local_name, size):
            total += size
    return total


def models_ready(directory: Path = MODELS, model_id: str | None = None) -> bool:
    """Fast check whether all required visual, acoustic, and English files for `model_id` exist."""
    for _base, _remote_name, _digest, local_name, size, _mirror in model_file_specs(model_id):
        if not _file_present_fast(directory, local_name, size):
            return False
    return True


def first_installed_model(directory: Path = MODELS) -> str | None:
    """Return highest-priority model ID currently installed locally, or None if none installed."""
    for mid in MODEL_IDS:
        if models_ready(directory, mid):
            return mid
    return None


def list_model_catalog(
    directory: Path = MODELS, active_model: str | None = None
) -> list[dict]:
    """Return full UI-ready model catalog with install status, missing download size & freeable size."""
    active_id = normalize_model_id(active_model)
    installed_map = {mid: models_ready(directory, mid) for mid in MODEL_IDS}
    specs_map = {mid: model_file_specs(mid) for mid in MODEL_IDS}

    out: list[dict] = []
    for mid in MODEL_IDS:
        meta = MODEL_CATALOG[mid]
        specs = specs_map[mid]
        total_b = sum(size for *_rest, size, _m in specs)
        miss_b = missing_bytes_fast(directory, mid)
        installed = installed_map[mid]

        # Unique bytes = files belonging to `mid` that NO other currently installed model uses.
        other_files: set[str] = set()
        for oid in MODEL_IDS:
            if oid != mid and installed_map[oid]:
                other_files.update(local_name for _, _, _, local_name, _, _ in specs_map[oid])
        unique_b = 0
        if installed:
            for _, _, _, local_name, size, _ in specs:
                if local_name not in other_files and (directory / local_name).is_file():
                    unique_b += (directory / local_name).stat().st_size

        out.append(
            {
                "id": mid,
                "name": meta["name"],
                "shortName": meta["shortName"],
                "badge": meta["badge"],
                "description": meta["description"],
                "repo": meta["repo"],
                "installed": installed,
                "active": mid == active_id and installed,
                "selected": mid == active_id,
                "totalBytes": total_b,
                "missingBytes": miss_b,
                "uniqueBytes": unique_b,
                "canDelete": bool(installed and mid != active_id),
                "supportsFaintWhisper": meta["supports_faint_whisper"],
            }
        )
    return out


def delete_model_bundle(
    model_id: str,
    directory: Path = MODELS,
    active_model: str | None = None,
) -> dict:
    """Safely delete files unique to `model_id` without removing files shared by other installed models."""
    if model_id not in MODEL_CATALOG:
        raise ValueError(f"Unknown model: {model_id}")
    active_id = normalize_model_id(active_model)
    if model_id == active_id and models_ready(directory, active_id):
        raise ValueError("Switch to another model before deleting the active model.")

    protected: set[str] = set()
    for oid in MODEL_IDS:
        if oid != model_id and models_ready(directory, oid):
            protected.update(local_name for _, _, _, local_name, _, _ in model_file_specs(oid))

    removed: list[str] = []
    freed = 0
    for _, _, _, local_name, _, _ in model_file_specs(model_id):
        if local_name in protected:
            continue
        target = directory / local_name
        if target.is_file():
            freed += target.stat().st_size
            target.unlink()
            removed.append(local_name)

    return {
        "deleted": model_id,
        "freedBytes": freed,
        "removedFiles": removed,
        "models": list_model_catalog(directory, active_id),
    }


def _probe_range(url: str) -> tuple[str, int] | None:
    """Check whether the resolved URL supports HTTP byte ranges and return (final_url, size)."""
    try:
        req = Request(url, headers={"Range": "bytes=0-0", "User-Agent": "SilentWhisper/3.0"})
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
                        "User-Agent": "SilentWhisper/3.0",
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
    model_id: str | None = None,
    on_progress: ProgressFn | None = None,
) -> None:
    if legacy:
        base, files = LEGACY_ENGLISH_BASE, LEGACY_ENGLISH_FILES
    elif english:
        base, files = ENGLISH_BASE, ENGLISH_FILES
    elif model_id is not None:
        meta = MODEL_CATALOG[normalize_model_id(model_id)]
        base, files = meta["base"], meta["files"]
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
        origin = BASE_V3 if base == BASE and remote_name in {"tokens.json", *SW3_PRO_ACOUSTIC_FILES} else base
        mirror = os.environ.get("SILENT_WHISPER_HF_BASE")
        urls = (
            [f"{mirror}/{local_name}", f"{origin}/{remote_name}"]
            if mirror
            else [f"{origin}/{remote_name}"]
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


def ensure_all_models(
    directory: Path = MODELS,
    on_progress: ProgressFn | None = None,
    model_id: str | None = None,
) -> None:
    """Download visual, acoustic (if applicable), and SmolLM2-360M files for `model_id`."""
    flat = model_file_specs(model_id)
    # Count only missing bytes toward progress when switching/adding incremental models!
    pending = [
        item
        for item in flat
        if not ((directory / item[3]).is_file() and verify(directory / item[3], item[2]))
    ]
    grand_total = sum(size for _, _, _, _, size, _ in pending)
    if grand_total == 0:
        if on_progress:
            on_progress("Verified", 1, 1)
        return
    done = 0
    directory.mkdir(exist_ok=True, parents=True)
    for base, remote_name, digest, local_name, size, mirror in pending:
        target = directory / local_name
        urls = [f"{mirror}/{local_name}"]
        primary = f"{base}/{remote_name}"
        if primary not in urls:
            urls.append(primary)
        last_err = None
        for url in urls:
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
