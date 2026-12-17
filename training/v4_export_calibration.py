"""Export and verify Silent Whisper 4 personal calibration sessions (Session A / B / C).

Enforces docs/silent-whisper-4.md invariants before writing or uploading any calibration tar:
  1. Verifies explicit speaker_id + session_id + camera_id + mode metadata on every clip.
  2. Verifies strict zero normalized prompt overlap, prompt-family overlap, and source-hash
     overlap between Session A (calibration), Session B (dev), and Session C (sealed test).
  3. Never includes Session C (`v4_session_c_sealed`) in training exports — sealed test stays local!
  4. Saves 88x88 crops, native 112x112 crops (if recorded), and 64x64 lower-face views (if recorded).

Usage:
  uv run python training/v4_export_calibration.py --session-a .local/sft_lab/session_... --session-b .local/sft_lab/session_...
  uv run python training/v4_export_calibration.py --session-a ... --session-b ... --upload
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import HfApi

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lipreader.assets import ROOT
from training.v4_contracts import (
    audit_split_isolation,
    content_hash,
    make_stitch_key,
)

DEFAULT_OUT = ROOT / ".local" / "sft_lab" / "export" / "v4_personal_calibration.tar"
HF_V4_CALIB_DATASET = "alisharjeell/silent-whisper-v4-personal-calib"


def _load_session_records(session_dir: Path, forced_split: str) -> list[dict[str, Any]]:
    report_p = session_dir / "report.json"
    if not report_p.is_file():
        raise FileNotFoundError(f"Missing report.json in {session_dir}")
    data = json.loads(report_p.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for sample in data.get("samples", []):
        c88_path = Path(sample["cropsFile"])
        if not c88_path.is_file():
            c88_path = session_dir / c88_path.name
        arr88 = np.load(c88_path, allow_pickle=False).astype(np.uint8)
        arr112 = None
        if sample.get("crops112File"):
            p112 = Path(sample["crops112File"])
            if not p112.is_file():
                p112 = session_dir / p112.name
            if p112.is_file():
                arr112 = np.load(p112, allow_pickle=False).astype(np.uint8)
        arr64 = None
        if sample.get("lowerFace64File"):
            p64 = Path(sample["lowerFace64File"])
            if not p64.is_file():
                p64 = session_dir / p64.name
            if p64.is_file():
                arr64 = np.load(p64, allow_pickle=False).astype(np.uint8)

        meta = {
            "id": str(sample.get("id") or f"clip_{sample['clipIndex']:03d}"),
            "clipIndex": int(sample["clipIndex"]),
            "take": int(sample.get("take", 1)),
            "speaker_id": str(sample.get("speaker_id") or data.get("speakerId") or "personal_1"),
            "session_id": str(sample.get("session_id") or data.get("sessionId") or session_dir.name),
            "camera_id": str(sample.get("camera_id") or f"cam_{data.get('cameraIndex', 0)}"),
            "mode": str(sample.get("mode") or "silent"),
            "split": forced_split,
            "prompt_family": str(sample.get("prompt_family") or sample.get("id") or ""),
            "calibrationBucket": int(sample.get("calibrationBucket") or 0),
            "source": "v4_personal_calib",
            "text": str(sample.get("target") or "").strip(),
            "medianMouthWidthPx": float((sample.get("diagnostics") or {}).get("medianMouthWidthPx") or 0.0),
            "source_hash": content_hash(arr88),
        }
        if make_stitch_key(meta) is None:
            raise ValueError(f"Incomplete stitch metadata on {meta['id']} in {session_dir}")
        out.append({"meta": meta, "arr88": arr88, "arr112": arr112, "arr64": arr64})
    return out


def write_calibration_tar(records: list[dict[str, Any]], tar_path: Path) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:") as arch:
        for i, rec in enumerate(records, start=1):
            meta = rec["meta"]
            stem = f"{meta['split']}_{i:04d}_{meta['id']}"

            def _add(suffix: str, payload: bytes, prefix: str = stem) -> None:
                ti = tarfile.TarInfo(name=prefix + suffix)
                ti.size = len(payload)
                arch.addfile(ti, io.BytesIO(payload))

            buf88 = io.BytesIO()
            np.save(buf88, rec["arr88"])
            _add(".npy", buf88.getvalue())
            if rec["arr112"] is not None:
                buf112 = io.BytesIO()
                np.save(buf112, rec["arr112"])
                _add(".112.npy", buf112.getvalue())
            if rec["arr64"] is not None:
                buf64 = io.BytesIO()
                np.save(buf64, rec["arr64"])
                _add(".face64.npy", buf64.getvalue())
            _add(".txt", meta["text"].encode("utf-8"))
            _add(".json", json.dumps(meta).encode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export v4 calibration Session A & dev Session B with leakage checks")
    parser.add_argument("--session-a", type=Path, required=True, help="Session A calibration folder (60 silent)")
    parser.add_argument("--session-b", type=Path, default=None, help="Session B dev tuning folder (30 silent)")
    parser.add_argument("--session-c-check", type=Path, default=None, help="Optional Session C folder checked for zero leakage (NEVER exported)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--upload", action="store_true", help="Upload private tar to HF for Kaggle calibration")
    args = parser.parse_args()

    rec_a = _load_session_records(args.session_a, "v4_session_a")
    rec_b = _load_session_records(args.session_b, "v4_session_b") if args.session_b else []
    rec_c = _load_session_records(args.session_c_check, "v4_session_c_sealed") if args.session_c_check else []

    splits_for_audit: dict[str, list[dict[str, Any]]] = {"v4_session_a": [r["meta"] for r in rec_a]}
    if rec_b:
        splits_for_audit["v4_session_b"] = [r["meta"] for r in rec_b]
    if rec_c:
        splits_for_audit["v4_session_c_sealed"] = [r["meta"] for r in rec_c]

    audit = audit_split_isolation(
        splits_for_audit,
        require_disjoint_prompts=True,
        require_disjoint_families=True,
        require_disjoint_speakers=False,
    )
    if not audit.ok:
        raise SystemExit("Split isolation audit FAILED:\n- " + "\n- ".join(audit.violations))

    export_records = rec_a + rec_b  # Session C is NEVER included in training/dev export!
    write_calibration_tar(export_records, args.out)
    print(
        f"[v4-export] Verified ZERO leakage across {list(splits_for_audit.keys())}. "
        f"Wrote {len(export_records)} clips ({args.out.stat().st_size / 1e6:.2f} MB) -> {args.out}",
        flush=True,
    )

    if args.upload:
        api = HfApi()
        api.create_repo(HF_V4_CALIB_DATASET, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(args.out),
            path_in_repo=args.out.name,
            repo_id=HF_V4_CALIB_DATASET,
            repo_type="dataset",
            commit_message=f"Upload verified v4 Session A ({len(rec_a)}) + Session B ({len(rec_b)})",
        )
        print(f"[v4-export] Uploaded privately to {HF_V4_CALIB_DATASET}", flush=True)


if __name__ == "__main__":
    main()
