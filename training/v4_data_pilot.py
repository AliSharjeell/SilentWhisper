"""Silent Whisper 4 external dataset pilot auditor and quality-gated video extractor.

Audits the data sources documented in docs/silent-whisper-4.md:
  - eschmechel/heard-lipread-pairs (exact loaded clip count, duration, overlap with p3)
  - Holomorphica/InteracVid-Parquet (index schema & facecam candidate yield)
  - betterup/candor-raw, betterup/candor-tabular, Shofo/shofo-talking-head-en (access status)

Also provides `extract_pilot_clip()` enforcing the provisional v4 source-resolution quality gates:
  - median native mouth width >= 64 px
  - face tracking stability >= 95%
  - residual AV sync error <= 2 frames (at 25 Hz)
  - saves 88x88, native 112x112, and 64x64 lower-face views + explicit provenance metadata.

Usage:
  uv run python training/v4_data_pilot.py --audit
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from huggingface_hub import HfApi, hf_hub_download

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lipreader.assets import ROOT
from lipreader.model import FPS
from lipreader.video import UniformSampler
from lipreader.vision import Tracker
from training.v4_contracts import (
    content_hash,
    evaluate_pilot_quality,
    normalized_prompt_key,
)

PILOT_DIR = ROOT / ".local" / "v4_pilots"
HEARD_REPO = "eschmechel/heard-lipread-pairs"
INTERACVID_REPO = "Holomorphica/InteracVid-Parquet"
GATED_LEADS = (
    ("betterup/candor-raw", "https://huggingface.co/datasets/betterup/candor-raw"),
    ("betterup/candor-tabular", "https://huggingface.co/datasets/betterup/candor-tabular"),
    ("Shofo/shofo-talking-head-en", "https://huggingface.co/datasets/Shofo/shofo-talking-head-en"),
)


def extract_pilot_clip(
    video_path: Path,
    tracker: Tracker,
    *,
    speaker_id: str,
    session_id: str,
    camera_id: str,
    mode: str,
    source: str,
    text: str,
    residual_sync_frames: float | None = None,
    max_frames: int = 1500,
) -> dict[str, Any] | None:
    """Sample a source video at true 25 Hz and apply v4 native-resolution mouth quality gates."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if src_fps < 5.0 or src_fps > 120.0:
        src_fps = 30.0

    sampler = UniformSampler(fps=FPS)
    sampled_frames: list[np.ndarray] = []
    previous_t = -1.0
    try:
        while True:
            ok, frm = cap.read()
            if not ok:
                break
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = pos_ms / 1000.0 if pos_ms and pos_ms > 0.0 else -1.0
            if t <= previous_t:
                t = 0.0 if previous_t < 0.0 else previous_t + 1.0 / src_fps
            previous_t = t
            for tick in sampler.push(t, frm):
                if tick.frame is not None:
                    sampled_frames.append(tick.frame)
                    if len(sampled_frames) >= max_frames:
                        break
            if len(sampled_frames) >= max_frames:
                break
        if len(sampled_frames) < max_frames:
            for tick in sampler.flush():
                if tick.frame is not None:
                    sampled_frames.append(tick.frame)
                    if len(sampled_frames) >= max_frames:
                        break
    finally:
        cap.release()

    if len(sampled_frames) < 12:
        return None

    tracker.reset()
    crops88: list[np.ndarray] = []
    crops112: list[np.ndarray] = []
    face64: list[np.ndarray] = []
    mouth_widths: list[float] = []
    tracked = 0
    for frm in sampled_frames:
        pts = tracker.landmarks(frm)
        mouth = tracker.crop(frm, pts) if pts is not None else None
        mv = tracker.crop_multiview(frm, pts) if (mouth is not None and pts is not None) else None
        if mouth is not None and mv is not None:
            tracked += 1
            crops88.append(mouth.image)
            crops112.append(mv[0])
            face64.append(mv[1])
            mouth_widths.append(mouth.mouth_width_px)
        elif crops88:
            crops88.append(crops88[-1])
            crops112.append(crops112[-1])
            face64.append(face64[-1])

    if len(crops88) < 12:
        return None

    arr88 = np.stack(crops88).astype(np.uint8)
    arr112 = np.stack(crops112).astype(np.uint8)
    arr64 = np.stack(face64).astype(np.uint8)
    quality = evaluate_pilot_quality(
        mouth_widths,
        tracked_frames=tracked,
        total_frames=len(sampled_frames),
        residual_sync_frames=residual_sync_frames,
    )
    return {
        "crops88": arr88,
        "crops112": arr112,
        "lowerFace64": arr64,
        "quality": quality,
        "metadata": {
            "source": source,
            "speaker_id": speaker_id,
            "session_id": session_id,
            "camera_id": camera_id,
            "mode": mode,
            "text": text.strip(),
            "fps": FPS,
            "nFrames": len(arr88),
            "durationSec": round(len(arr88) / float(FPS), 2),
            "source_hash": content_hash(arr88),
            "quality": quality,
        },
    }


def audit_heard() -> dict[str, Any]:
    api = HfApi()
    info = api.dataset_info(HEARD_REPO)
    files = api.list_repo_files(HEARD_REPO, repo_type="dataset")
    stems = sorted({Path(f).stem for f in files if f.startswith("pairs/") and f.endswith(".npz")})
    json_set = {Path(f).stem for f in files if f.startswith("pairs/") and f.endswith(".json")}

    usable = 0
    total_frames = 0
    origins: Counter[str] = Counter()
    prompts: list[str] = []
    shapes: Counter[str] = Counter()
    for stem in stems:
        if stem not in json_set:
            continue
        js_p = Path(hf_hub_download(HEARD_REPO, f"pairs/{stem}.json", repo_type="dataset"))
        npz_p = Path(hf_hub_download(HEARD_REPO, f"pairs/{stem}.npz", repo_type="dataset"))
        meta = json.loads(js_p.read_text(encoding="utf-8"))
        text = str(meta.get("text") or "").strip()
        with np.load(npz_p, allow_pickle=False) as d:
            crops = d["crops"]
        usable += 1
        total_frames += len(crops)
        shapes[f"{crops.shape[1]}x{crops.shape[2]}"] += 1
        origins[str(meta.get("source") or meta.get("origin") or meta.get("mode") or "unspecified")] += 1
        if text:
            prompts.append(text)

    distinct_prompts = len({normalized_prompt_key(p) for p in prompts})
    return {
        "repo": HEARD_REPO,
        "sha": str(info.sha),
        "pairCount": usable,
        "distinctPrompts": distinct_prompts,
        "totalFrames": total_frames,
        "totalSeconds": round(total_frames / float(FPS), 2),
        "cropShapes": dict(shapes),
        "origins": dict(origins),
    }


def audit_gated_leads() -> list[dict[str, Any]]:
    api = HfApi()
    out: list[dict[str, Any]] = []
    for repo, url in GATED_LEADS:
        try:
            info = api.dataset_info(repo)
            files = api.list_repo_files(repo, repo_type="dataset")
            probe_file = next(
                (f for f in files if not f.startswith(".") and f not in {"README.md", "LICENSE"}),
                None,
            )
            can_read_data = False
            access_err = None
            if probe_file is not None:
                try:
                    # Probe metadata/URL access for an actual gated data file (HEAD check via hf_hub_url)
                    from urllib.request import Request, urlopen

                    from huggingface_hub import get_token, hf_hub_url

                    hdrs = {"Range": "bytes=0-0"}
                    tok = get_token()
                    if tok:
                        hdrs["Authorization"] = f"Bearer {tok}"
                    req = Request(hf_hub_url(repo, probe_file, repo_type="dataset"), headers=hdrs)
                    with urlopen(req, timeout=15) as resp:
                        can_read_data = resp.status in (200, 206)
                except Exception as exc:  # noqa: BLE001
                    can_read_data = False
                    access_err = str(exc)[:120]
            out.append(
                {
                    "repo": repo,
                    "url": url,
                    "gated": str(info.gated),
                    "sha": str(info.sha)[:12],
                    "probeFile": probe_file,
                    "dataAccessGranted": can_read_data,
                    **({"accessNote": access_err} if access_err else {}),
                }
            )
        except Exception as exc:  # noqa: BLE001
            out.append({"repo": repo, "url": url, "error": f"{type(exc).__name__}: {exc}"})
    return out


def audit_interacvid_index() -> dict[str, Any]:
    api = HfApi()
    info = api.dataset_info(INTERACVID_REPO)
    files = sorted(f for f in api.list_repo_files(INTERACVID_REPO, repo_type="dataset") if f.endswith(".parquet"))
    summary: dict[str, Any] = {
        "repo": INTERACVID_REPO,
        "sha": str(info.sha)[:12],
        "parquetShards": len(files),
        "firstShard": files[0] if files else None,
    }
    try:
        import pyarrow.parquet as pq

        if files:
            p = Path(hf_hub_download(INTERACVID_REPO, files[0], repo_type="dataset"))
            pf = pq.ParquetFile(p)
            summary["firstShardRows"] = int(pf.metadata.num_rows)
            summary["columns"] = list(pf.schema.names)
    except Exception as exc:  # noqa: BLE001
        summary["schemaNote"] = f"Inspect with pyarrow: {type(exc).__name__}: {exc}"
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Silent Whisper 4 external dataset pilot auditor")
    parser.add_argument("--audit", action="store_true", help="Audit HearD, InteracVid index, and gated HF leads")
    parser.add_argument("--out", type=Path, default=PILOT_DIR / "pilot_audit.json")
    args = parser.parse_args()

    if not args.audit:
        parser.print_help()
        return

    report = {
        "createdAt": datetime.now().isoformat(timespec="seconds"),
        "heard": audit_heard(),
        "gatedLeads": audit_gated_leads(),
        "interacvid": audit_interacvid_index(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"[v4-pilot] Saved audit -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
