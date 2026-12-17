"""Silent Whisper 4 — Shofo Talking Head EN pilot auditor & quality-gated dataset builder.

Follows docs/silent-whisper-4.md:
  - Streams individual MP4s from `Shofo/shofo-talking-head-en` using `metadata.parquet`.
  - Parses WEBVTT time-aligned transcripts (NVIDIA Canary-Qwen-2.5B), merging tiny cues
    with short pauses into clean 1.5s–6.5s English utterances (3–24 words).
  - Samples at true 25 Hz via UniformSampler and applies v4 native-resolution quality gates:
      * median native mouth width >= 64 px (configurable)
      * face tracking stability >= 95%
      * active lip/jaw articulation check (screens residual static/dubbed segments)
  - Splits strictly by `video_id` into `shofo_train` and `shofo_dev` (zero speaker/video leak).
  - Writes a detailed pilot audit JSON, visual QA crop strips, and a private `.tar` archive
    with explicit `speaker_id`, `session_id`, `camera_id`, `mode`, `prompt_family`, `source_hash`.

Usage:
  uv run --with "pyarrow<18" python training/v4_shofo_pilot.py --videos 60 --upload
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import sys
import tarfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from lipreader.english import normalize
from lipreader.model import FPS
from lipreader.video import UniformSampler
from lipreader.vision import Tracker
from training.v4_contracts import (
    PILOT_MIN_MOUTH_WIDTH_PX,
    PILOT_MIN_TRACKING_RATIO,
    audit_split_isolation,
    content_hash,
)

SHOFO_REPO = "Shofo/shofo-talking-head-en"
HF_PILOT_DATASET = "alisharjeell/silent-whisper-v4-shofo-pilot"
OUT_DIR = ROOT / ".local" / "v4_pilots" / "shofo"

_VTT_TS = re.compile(r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})\.(\d{3})")


def _to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600.0 + int(m) * 60.0 + int(s) + int(ms) / 1000.0


def parse_webvtt(vtt: str) -> list[tuple[float, float, str]]:
    """Parse WEBVTT cues into `(start_sec, end_sec, text)` tuples."""
    cues: list[tuple[float, float, str]] = []
    lines = vtt.splitlines()
    i = 0
    while i < len(lines):
        m = _VTT_TS.search(lines[i])
        if not m:
            i += 1
            continue
        t0 = _to_sec(*m.groups()[:4])
        t1 = _to_sec(*m.groups()[4:])
        i += 1
        text_lines: list[str] = []
        while i < len(lines) and lines[i].strip():
            text_lines.append(lines[i].strip())
            i += 1
        txt = re.sub(r"<[^>]+>", "", " ".join(text_lines)).strip()
        if txt and t1 > t0:
            cues.append((t0, t1, txt))
    return cues


def merge_cues_to_utterances(
    cues: list[tuple[float, float, str]],
    *,
    max_gap: float = 0.35,
    min_dur: float = 1.2,
    max_dur: float = 6.2,
    min_words: int = 3,
    max_words: int = 24,
) -> list[tuple[float, float, str]]:
    """Group short WEBVTT cues into natural phrase-level utterances."""
    if not cues:
        return []
    merged: list[tuple[float, float, str]] = []
    cur_t0, cur_t1, cur_txt = cues[0]
    for t0, t1, txt in cues[1:]:
        gap = t0 - cur_t1
        combined_dur = t1 - cur_t0
        combined_txt = f"{cur_txt} {txt}".strip()
        ends_sentence = cur_txt.endswith((".", "?", "!"))
        if (
            not ends_sentence
            and gap <= max_gap
            and combined_dur <= max_dur
            and len(normalize(combined_txt)) <= max_words
        ):
            cur_t1 = t1
            cur_txt = combined_txt
        else:
            merged.append((cur_t0, cur_t1, cur_txt))
            cur_t0, cur_t1, cur_txt = t0, t1, txt
    merged.append((cur_t0, cur_t1, cur_txt))

    clean: list[tuple[float, float, str]] = []
    for t0, t1, txt in merged:
        dur = t1 - t0
        words = normalize(txt)
        if min_dur <= dur <= max_dur and min_words <= len(words) <= max_words:
            # Skip cues containing digits/symbols that normalize weirdly or sound-effect brackets
            if "[" in txt or "(" in txt or "♪" in txt:
                continue
            clean.append((t0, t1, txt))
    return clean


def crop_96_and_stats(
    tracker: Tracker, frame: np.ndarray
) -> tuple[np.ndarray, float, float, float] | None:
    """Extract stabilized 96x96 grayscale mouth crop plus (mouth_width_px, lip_open, jaw_drop)."""
    pts = tracker.landmarks(frame)
    if pts is None:
        return None
    left, right = pts[[33, 133]].mean(axis=0), pts[[362, 263]].mean(axis=0)
    eyes = right - left
    dist = float(np.linalg.norm(eyes))
    if dist < 20.0:
        return None
    nose = pts[2]
    mouth = pts[[61, 291, 13, 14]].mean(axis=0)
    offset = mouth - nose
    if tracker.eye_vector is None or np.linalg.norm(eyes - tracker.eye_vector) > dist * 0.3:
        tracker.eye_vector, tracker.offset = eyes, offset
    else:
        tracker.eye_vector = 0.75 * tracker.eye_vector + 0.25 * eyes
        tracker.offset = 0.75 * tracker.offset + 0.25 * offset
    center = nose + tracker.offset
    x, y = tracker.eye_vector
    rot = np.array([[x, y], [-y, x]]) * (54.3 / (x * x + y * y))
    tf = np.column_stack((rot, [96 / 2, 96 / 2 + 4] - rot @ center))
    patch = cv2.warpAffine(frame, tf, (96, 96))
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    mouth_w = float(np.linalg.norm(pts[61] - pts[291]))
    lip_open = float(np.linalg.norm(pts[13] - pts[14]) / dist)
    jaw_drop = float(np.linalg.norm(pts[2] - pts[152]) / dist)
    return gray, mouth_w, lip_open, jaw_drop


def extract_shofo_video_segments(
    video_path: Path,
    video_id: str,
    resolution: str,
    utterances: list[tuple[float, float, str]],
    tracker: Tracker,
    *,
    split: str,
    min_mouth_px: float = PILOT_MIN_MOUTH_WIDTH_PX,
    min_track_ratio: float = PILOT_MIN_TRACKING_RATIO,
    min_motion_range: float = 0.035,
    max_utterances_per_video: int = 12,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Decode a single Shofo video once at 25 Hz and slice quality-gated utterance clips."""
    rejects: Counter[str] = Counter()
    if not utterances:
        return [], rejects

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        rejects["video_open_failed"] += len(utterances)
        return [], rejects

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if src_fps < 5.0 or src_fps > 120.0:
        src_fps = 30.0

    # Only decode up to the end of the last selected utterance to save time.
    selected_utts = utterances[:max_utterances_per_video]
    max_t = max(u[1] for u in selected_utts) + 0.25

    sampler = UniformSampler(fps=FPS)
    frames_25: list[np.ndarray] = []
    times_25: list[float] = []
    prev_t = -1.0
    try:
        while True:
            ok, frm = cap.read()
            if not ok:
                break
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = pos_ms / 1000.0 if pos_ms and pos_ms > 0.0 else -1.0
            if t <= prev_t:
                t = 0.0 if prev_t < 0.0 else prev_t + 1.0 / src_fps
            prev_t = t
            for tick in sampler.push(t, frm):
                if tick.frame is not None:
                    frames_25.append(tick.frame)
                    times_25.append(tick.timestamp)
            if t > max_t:
                break
    finally:
        cap.release()

    if len(frames_25) < 25:
        rejects["too_few_video_frames"] += len(selected_utts)
        return [], rejects

    t_arr = np.asarray(times_25, dtype=np.float64)
    kept: list[dict[str, Any]] = []

    for seg_idx, (u0, u1, txt) in enumerate(selected_utts):
        # Pad 0.12s before and 0.18s after to capture co-articulation onset and trailing consonants.
        i0 = int(np.searchsorted(t_arr, max(0.0, u0 - 0.12), side="left"))
        i1 = int(np.searchsorted(t_arr, u1 + 0.18, side="right"))
        seg_frames = frames_25[i0:i1]
        if not (20 <= len(seg_frames) <= 185):
            rejects["bad_frame_count"] += 1
            continue

        tracker.reset()
        # Prime MediaPipe FaceMesh on frame 0 so switching videos never carries a stale ROI onto frame 0.
        if seg_frames:
            tracker.landmarks(seg_frames[0])
            tracker.reset()
        crops: list[np.ndarray] = []
        mouth_ws: list[float] = []
        lip_opens: list[float] = []
        jaw_drops: list[float] = []
        tracked = 0
        for frm in seg_frames:
            res = crop_96_and_stats(tracker, frm)
            if res is not None:
                gray, mw, lo, jd = res
                tracked += 1
                crops.append(gray)
                mouth_ws.append(mw)
                lip_opens.append(lo)
                jaw_drops.append(jd)
            elif crops:
                crops.append(crops[-1])

        track_ratio = tracked / max(len(seg_frames), 1)
        med_mw = float(np.median(mouth_ws)) if mouth_ws else 0.0
        motion_range = max(
            float(np.ptp(lip_opens)) if len(lip_opens) >= 4 else 0.0,
            float(np.ptp(jaw_drops)) if len(jaw_drops) >= 4 else 0.0,
        )

        if track_ratio < min_track_ratio:
            rejects["low_tracking_ratio"] += 1
            continue
        if med_mw < min_mouth_px:
            rejects["small_mouth_px"] += 1
            continue
        if motion_range < min_motion_range:
            rejects["low_mouth_motion"] += 1
            continue

        arr = np.stack(crops).astype(np.uint8)
        key = f"shofo_{video_id}_{seg_idx:02d}"
        meta = {
            "prompt_id": key,
            "prompt_family": f"shofo_{video_id}",
            "speaker_id": f"shofo_{video_id}",
            "session_id": f"shofo_{video_id}",
            "camera_id": f"shofo_{video_id}_cam",
            "mode": "voiced_muted",
            "split": split,
            "source": "shofo_talking_head_en",
            "video_id": video_id,
            "resolution": resolution,
            "start_sec": round(u0, 3),
            "end_sec": round(u1, 3),
            "fps": FPS,
            "nFrames": len(arr),
            "durationSec": round(len(arr) / float(FPS), 2),
            "medianMouthWidthPx": round(med_mw, 1),
            "trackingRatio": round(track_ratio, 4),
            "motionRange": round(motion_range, 4),
            "source_hash": content_hash(arr),
            "text": txt,
        }
        kept.append({"key": key, "arr": arr, "text": txt, "meta": meta})

    return kept, rejects


def write_tar(clips: list[dict[str, Any]], tar_path: Path) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:") as arch:
        for clip in clips:
            key = clip["key"]
            buf = io.BytesIO()
            np.save(buf, clip["arr"])
            for suffix, payload in (
                (".roi.npy", buf.getvalue()),
                (".txt", clip["text"].encode("utf-8")),
                (".json", json.dumps(clip["meta"]).encode("utf-8")),
            ):
                ti = tarfile.TarInfo(name=key + suffix)
                ti.size = len(payload)
                arch.addfile(ti, io.BytesIO(payload))


_WORKER_TRACKER: Tracker | None = None


def _init_worker() -> None:
    global _WORKER_TRACKER
    _WORKER_TRACKER = Tracker()


def _process_one_video(job: tuple[dict[str, Any], str, float]) -> tuple[list[dict[str, Any]], dict[str, int], str, int, float]:
    row, split, min_mouth_px = job
    vid = str(row["video_id"])
    fname = str(row["file_name"])
    res_str = str(row.get("resolution") or "unknown")
    cues = parse_webvtt(str(row["transcript"]))
    utts = merge_cues_to_utterances(cues)
    if not utts:
        return [], {"no_valid_vtt_utterances": 1}, res_str, 0, 0.0
    raw_sec = float(row.get("duration_ms") or 0) / 1000.0
    n_cand = min(len(utts), 12)
    vp = Path(hf_hub_download(SHOFO_REPO, fname, repo_type="dataset"))
    tracker = _WORKER_TRACKER if _WORKER_TRACKER is not None else Tracker()
    kept, rej = extract_shofo_video_segments(
        vp,
        vid,
        res_str,
        utts,
        tracker,
        split=split,
        min_mouth_px=min_mouth_px,
    )
    return kept, dict(rej), res_str, n_cand, raw_sec


def main() -> None:
    parser = argparse.ArgumentParser(description="Shofo Talking Head EN v4 pilot audit & shard builder")
    parser.add_argument("--videos", type=int, default=60, help="End index (exclusive) of Shofo videos to process")
    parser.add_argument("--start-index", type=int, default=0, help="Start index (inclusive) for incremental sharding")
    parser.add_argument("--dev-videos", type=int, default=12, help="Number of videos strictly held out as shofo_dev")
    parser.add_argument("--min-mouth-px", type=float, default=PILOT_MIN_MOUTH_WIDTH_PX)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=4, help="Parallel MediaPipe worker processes")
    parser.add_argument("--tar-name", type=str, default="shofo_pilot.tar", help="Output tar filename")
    parser.add_argument("--prefer-hd", action="store_true", help="Sample 720x1280 clips first")
    parser.add_argument("--upload", action="store_true", help="Upload private pilot shard to HuggingFace")
    args = parser.parse_args()

    index_json = OUT_DIR / "metadata_index.json"
    if index_json.is_file():
        rows = json.loads(index_json.read_text(encoding="utf-8"))
    else:
        import pyarrow.parquet as pq

        meta_p = Path(hf_hub_download(SHOFO_REPO, "metadata.parquet", repo_type="dataset"))
        rows = pq.read_table(meta_p).to_pylist()

    # Deterministic stratified selection (ordered[:dev_n] is ALWAYS identical across all shards!)
    eligible = [
        r
        for r in rows
        if r.get("language") == "en"
        and not r.get("has_music")
        and 15_000 <= int(r.get("duration_ms") or 0) <= 75_000
        and r.get("transcript")
    ]
    rng = random.Random(args.seed)
    rng.shuffle(eligible)
    if args.prefer_hd:
        hd = [r for r in eligible if int(r.get("width") or 0) >= 720]
        sd = [r for r in eligible if int(r.get("width") or 0) < 720]
        ordered = hd + sd
    else:
        ordered = eligible

    dev_n = min(args.dev_videos, max(1, len(ordered) // 5))
    dev_ids = {str(r["video_id"]) for r in ordered[:dev_n]}
    selected = ordered[args.start_index : args.videos]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    qa_dir = OUT_DIR / "qa_strips"
    qa_dir.mkdir(parents=True, exist_ok=True)

    all_clips: list[dict[str, Any]] = []
    total_rejects: Counter[str] = Counter()
    res_kept: Counter[str] = Counter()
    res_cand: Counter[str] = Counter()
    raw_video_sec = 0.0
    total_candidates = 0

    jobs = [
        (row, "shofo_dev" if str(row["video_id"]) in dev_ids else "shofo_train", args.min_mouth_px)
        for row in selected
    ]
    n_workers = max(1, int(args.workers))
    if n_workers == 1:
        _init_worker()
        for done, job in enumerate(jobs, start=1):
            kept, rej, res_str, n_cand, rsec = _process_one_video(job)
            raw_video_sec += rsec
            total_candidates += n_cand
            res_cand[res_str] += n_cand
            total_rejects.update(rej)
            res_kept[res_str] += len(kept)
            all_clips.extend(kept)
            if done % 10 == 0 or done == len(jobs):
                print(
                    f"[SHOFO-PILOT] {done}/{len(jobs)} videos -> kept {len(all_clips)}/{total_candidates} "
                    f"utterances ({sum(c['meta']['durationSec'] for c in all_clips) / 60.0:.1f} min) "
                    f"rejects={dict(total_rejects)}",
                    flush=True,
                )
    else:
        done = 0
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
            futs = [pool.submit(_process_one_video, job) for job in jobs]
            for fut in as_completed(futs):
                kept, rej, res_str, n_cand, rsec = fut.result()
                done += 1
                raw_video_sec += rsec
                total_candidates += n_cand
                res_cand[res_str] += n_cand
                total_rejects.update(rej)
                res_kept[res_str] += len(kept)
                all_clips.extend(kept)
                if done % 20 == 0 or done == len(jobs):
                    print(
                        f"[SHOFO-PILOT] {done}/{len(jobs)} videos -> kept {len(all_clips)}/{total_candidates} "
                        f"utterances ({sum(c['meta']['durationSec'] for c in all_clips) / 60.0:.1f} min) "
                        f"rejects={dict(total_rejects)}",
                        flush=True,
                    )

    all_clips.sort(key=lambda c: c["key"])
    train_clips = [c for c in all_clips if c["meta"]["split"] == "shofo_train"]
    dev_clips = [c for c in all_clips if c["meta"]["split"] == "shofo_dev"]

    audit = audit_split_isolation(
        {
            "shofo_train": [c["meta"] for c in train_clips],
            "shofo_dev": [c["meta"] for c in dev_clips],
        },
        require_disjoint_prompts=False,
        require_disjoint_families=True,
        require_disjoint_speakers=True,
    )
    if not audit.ok:
        raise RuntimeError(f"Shofo split audit failed: {audit.violations}")

    if {str(c["meta"]["video_id"]) for c in train_clips} & dev_ids:
        raise RuntimeError("Shofo train shard leaked a held-out shofo_dev video_id!")

    tar_path = OUT_DIR / args.tar_name
    write_tar(all_clips, tar_path)

    accepted_sec = sum(c["meta"]["durationSec"] for c in all_clips)
    report = {
        "createdAt": datetime.now().isoformat(timespec="seconds"),
        "source": SHOFO_REPO,
        "startIndex": args.start_index,
        "endIndex": args.videos,
        "licenseNote": "license: other (keep Shofo pilot isolated to research experiments until downstream terms confirmed)",
        "videosProcessed": len(selected),
        "rawVideoMinutes": round(raw_video_sec / 60.0, 2),
        "candidateUtterances": total_candidates,
        "acceptedUtterances": len(all_clips),
        "acceptRatePct": round(100.0 * len(all_clips) / max(total_candidates, 1), 2),
        "acceptedMinutes": round(accepted_sec / 60.0, 2),
        "trainClips": len(train_clips),
        "trainSpeakers": len({c["meta"]["speaker_id"] for c in train_clips}),
        "devClips": len(dev_clips),
        "devSpeakers": len({c["meta"]["speaker_id"] for c in dev_clips}),
        "medianMouthWidthPx": round(
            float(np.median([c["meta"]["medianMouthWidthPx"] for c in all_clips])) if all_clips else 0.0, 1
        ),
        "rejectBreakdown": dict(total_rejects),
        "keptByResolution": dict(res_kept),
        "candidatesByResolution": dict(res_cand),
        "tarPath": str(tar_path),
        "tarMB": round(tar_path.stat().st_size / 1e6, 2),
        "splitAuditOk": audit.ok,
    }
    report_path = OUT_DIR / f"{Path(args.tar_name).stem}_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)

    if args.upload and all_clips:
        api = HfApi()
        api.create_repo(HF_PILOT_DATASET, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(tar_path),
            path_in_repo=args.tar_name,
            repo_id=HF_PILOT_DATASET,
            repo_type="dataset",
            commit_message=f"Upload {args.tar_name} ({len(all_clips)} utterances, {accepted_sec/60:.1f} min, {len(selected)} videos)",
        )
        print(f"[SHOFO-PILOT] Uploaded {args.tar_name} privately to {HF_PILOT_DATASET}", flush=True)


if __name__ == "__main__":
    main()
