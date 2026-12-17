"""Silent Whisper 4 â€” Kaggle CPU Shofo Sharded Extractor (Part 3: SD videos 489..900).

Runs 100% on Kaggle's free 4-core / 30 GB RAM CPU (zero local PC load, zero GPU quota).
Uses the exact same deterministic seed=2026 + prefer_hd ordering as `shofo_scale_250.tar`
so `ordered[:12]` (`shofo_dev`) is strictly isolated and never leaks into train shards.
Uploads `shofo_hd_250_489.tar` + report directly to private `alisharjeell/silent-whisper-v4-shofo-pilot`.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np

START_INDEX = 489
END_INDEX = 900
DEV_VIDEOS = 12
SEED = 2026
PREFER_HD = True
MIN_MOUTH_PX = 64.0
MIN_TRACK_RATIO = 0.95
MIN_MOTION_RANGE = 0.035
MAX_UTTS_PER_VIDEO = 12
TAR_NAME = "shofo_sd_489_900.tar"
FPS = 25

SHOFO_REPO = "Shofo/shofo-talking-head-en"
HF_PILOT_DATASET = "alisharjeell/silent-whisper-v4-shofo-pilot"
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
WORK_DIR = Path("/kaggle/working/shofo_extract") if Path("/kaggle/working").exists() else Path("./shofo_extract_work")
TMP_DIR = Path("/tmp/shofo_extract") if Path("/kaggle/working").exists() else WORK_DIR / "tmp"
LANDMARKER_PATH = TMP_DIR / "face_landmarker.task"

_VTT_TS = re.compile(r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})\.(\d{3})")
_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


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
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "mediapipe",
            "opencv-python-headless",
            "huggingface_hub",
            "pyarrow",
        ]
    )
    if not LANDMARKER_PATH.exists():
        LANDMARKER_PATH.write_bytes(urlopen(FACE_LANDMARKER_URL, timeout=60).read())


class KaggleFaceTracker:
    """Supports both MediaPipe 0.10.x `solutions.face_mesh` and MediaPipe 1.x `tasks.vision.FaceLandmarker`."""

    def __init__(self) -> None:
        import mediapipe as mp

        self.eye_vector: np.ndarray | None = None
        self.offset: np.ndarray | None = None
        self._mp = mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self._mode = "solutions"
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1, min_detection_confidence=0.5, min_tracking_confidence=0.5
            )
            self._landmarker = None
        else:
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import (
                FaceLandmarker,
                FaceLandmarkerOptions,
                RunningMode,
            )

            self._mode = "tasks"
            self._mesh = None
            opts = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(LANDMARKER_PATH)),
                running_mode=RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._landmarker = FaceLandmarker.create_from_options(opts)

    def reset(self) -> None:
        self.eye_vector = None
        self.offset = None

    def landmarks(self, frame: np.ndarray) -> np.ndarray | None:
        import cv2

        h, w = frame.shape[:2]
        small = cv2.resize(frame, (640, round(h * 640 / w))) if w > 640 else frame
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        if self._mode == "solutions":
            res = self._mesh.process(rgb).multi_face_landmarks
            if not res:
                self.eye_vector = self.offset = None
                return None
            return np.array([(p.x * w, p.y * h) for p in res[0].landmark], dtype=np.float64)
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect(mp_img).face_landmarks
        if not res:
            self.eye_vector = self.offset = None
            return None
        return np.array([(p.x * w, p.y * h) for p in res[0]], dtype=np.float64)


def _to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600.0 + int(m) * 60.0 + int(s) + int(ms) / 1000.0


def normalize_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower().replace("â€™", "'"))


def parse_webvtt(vtt: str) -> list[tuple[float, float, str]]:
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
    if not cues:
        return []
    merged: list[tuple[float, float, str]] = []
    cur_t0, cur_t1, cur_txt = cues[0]
    for t0, t1, txt in cues[1:]:
        gap = t0 - cur_t1
        combined_dur = t1 - cur_t0
        combined_txt = f"{cur_txt} {txt}".strip()
        if (
            not cur_txt.endswith((".", "?", "!"))
            and gap <= max_gap
            and combined_dur <= max_dur
            and len(normalize_words(combined_txt)) <= max_words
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
        words = normalize_words(txt)
        if min_dur <= dur <= max_dur and min_words <= len(words) <= max_words:
            if "[" in txt or "(" in txt or "â™ª" in txt:
                continue
            clean.append((t0, t1, txt))
    return clean


def sample_uniform_25hz(frames_t: list[tuple[float, np.ndarray]]) -> tuple[list[np.ndarray], list[float]]:
    if not frames_t:
        return [], []
    step = 1.0 / float(FPS)
    t_start = frames_t[0][0]
    t_end = frames_t[-1][0]
    if t_end <= t_start:
        return [frames_t[0][1]], [t_start]
    out_f: list[np.ndarray] = []
    out_t: list[float] = []
    idx = 0
    n = len(frames_t)
    t = t_start
    while t <= t_end + 1e-6:
        while idx + 1 < n and abs(frames_t[idx + 1][0] - t) <= abs(frames_t[idx][0] - t):
            idx += 1
        out_f.append(frames_t[idx][1])
        out_t.append(t)
        t += step
    return out_f, out_t


def crop_96_and_stats(
    tracker: KaggleFaceTracker, frame: np.ndarray
) -> tuple[np.ndarray, float, float, float] | None:
    import cv2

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


_WORKER_TRACKER: KaggleFaceTracker | None = None


def _init_worker() -> None:
    global _WORKER_TRACKER
    _WORKER_TRACKER = KaggleFaceTracker()


def _process_one_video(job: tuple[dict[str, Any], str, str | None]) -> tuple[list[dict[str, Any]], dict[str, int], str, int, float]:
    import cv2
    from huggingface_hub import hf_hub_download

    row, split, token = job
    vid = str(row["video_id"])
    fname = str(row["file_name"])
    res_str = str(row.get("resolution") or "unknown")
    cues = parse_webvtt(str(row["transcript"]))
    utts = merge_cues_to_utterances(cues)
    if not utts:
        return [], {"no_valid_vtt_utterances": 1}, res_str, 0, 0.0
    raw_sec = float(row.get("duration_ms") or 0) / 1000.0
    selected_utts = utts[:MAX_UTTS_PER_VIDEO]
    n_cand = len(selected_utts)
    rejects: Counter[str] = Counter()

    try:
        vp = Path(hf_hub_download(SHOFO_REPO, fname, repo_type="dataset", token=token))
    except Exception:  # noqa: BLE001
        return [], {"download_failed": n_cand}, res_str, n_cand, raw_sec

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        return [], {"video_open_failed": n_cand}, res_str, n_cand, raw_sec

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if src_fps < 5.0 or src_fps > 120.0:
        src_fps = 30.0
    max_t = max(u[1] for u in selected_utts) + 0.25
    raw_frames: list[tuple[float, np.ndarray]] = []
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
            raw_frames.append((t, frm))
            if t > max_t:
                break
    finally:
        cap.release()
        # Free cached MP4 disk space immediately on Kaggle!
        with contextlib.suppress(OSError):
            real_vp = vp.resolve()
            if real_vp.exists():
                real_vp.unlink(missing_ok=True)

    frames_25, times_25 = sample_uniform_25hz(raw_frames)
    if len(frames_25) < 25:
        return [], {"too_few_video_frames": n_cand}, res_str, n_cand, raw_sec

    t_arr = np.asarray(times_25, dtype=np.float64)
    tracker = _WORKER_TRACKER if _WORKER_TRACKER is not None else KaggleFaceTracker()
    kept: list[dict[str, Any]] = []

    for seg_idx, (u0, u1, txt) in enumerate(selected_utts):
        i0 = int(np.searchsorted(t_arr, max(0.0, u0 - 0.12), side="left"))
        i1 = int(np.searchsorted(t_arr, u1 + 0.18, side="right"))
        seg_frames = frames_25[i0:i1]
        if not (20 <= len(seg_frames) <= 185):
            rejects["bad_frame_count"] += 1
            continue

        tracker.reset()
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
        if track_ratio < MIN_TRACK_RATIO:
            rejects["low_tracking_ratio"] += 1
            continue
        if med_mw < MIN_MOUTH_PX:
            rejects["small_mouth_px"] += 1
            continue
        if motion_range < MIN_MOTION_RANGE:
            rejects["low_mouth_motion"] += 1
            continue

        arr = np.stack(crops).astype(np.uint8)
        key = f"shofo_{vid}_{seg_idx:02d}"
        meta = {
            "prompt_id": key,
            "prompt_family": f"shofo_{vid}",
            "speaker_id": f"shofo_{vid}",
            "session_id": f"shofo_{vid}",
            "camera_id": f"shofo_{vid}_cam",
            "mode": "voiced_muted",
            "split": split,
            "source": "shofo_talking_head_en",
            "video_id": vid,
            "resolution": res_str,
            "start_sec": round(u0, 3),
            "end_sec": round(u1, 3),
            "fps": FPS,
            "nFrames": len(arr),
            "durationSec": round(len(arr) / float(FPS), 2),
            "medianMouthWidthPx": round(med_mw, 1),
            "trackingRatio": round(track_ratio, 4),
            "motionRange": round(motion_range, 4),
            "source_hash": hashlib.sha256(arr.tobytes()).hexdigest()[:16],
            "text": txt,
        }
        kept.append({"key": key, "arr": arr, "text": txt, "meta": meta})

    return kept, dict(rejects), res_str, n_cand, raw_sec


def main() -> None:
    bootstrap()
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    token = get_hf_token()
    if token:
        os.environ["HF_TOKEN"] = token

    t0 = time.time()
    meta_p = Path(hf_hub_download(SHOFO_REPO, "metadata.parquet", repo_type="dataset", token=token))
    rows = pq.read_table(meta_p).to_pylist()
    eligible = [
        r
        for r in rows
        if r.get("language") == "en"
        and not r.get("has_music")
        and 15_000 <= int(r.get("duration_ms") or 0) <= 75_000
        and r.get("transcript")
    ]
    rng = random.Random(SEED)
    rng.shuffle(eligible)
    if PREFER_HD:
        hd = [r for r in eligible if int(r.get("width") or 0) >= 720]
        sd = [r for r in eligible if int(r.get("width") or 0) < 720]
        ordered = hd + sd
    else:
        ordered = eligible

    dev_ids = {str(r["video_id"]) for r in ordered[:DEV_VIDEOS]}
    selected = ordered[START_INDEX:END_INDEX]
    print(f"[SHOFO-KAGGLE] Processing slice [{START_INDEX}:{END_INDEX}] = {len(selected)} videos on {os.cpu_count()} CPUs", flush=True)

    jobs = [
        (row, "shofo_dev" if str(row["video_id"]) in dev_ids else "shofo_train", token)
        for row in selected
    ]
    all_clips: list[dict[str, Any]] = []
    total_rejects: Counter[str] = Counter()
    res_kept: Counter[str] = Counter()
    raw_video_sec = 0.0
    total_candidates = 0
    done = 0

    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 2), initializer=_init_worker) as pool:
        futs = [pool.submit(_process_one_video, job) for job in jobs]
        for fut in as_completed(futs):
            kept, rej, res_str, n_cand, rsec = fut.result()
            done += 1
            raw_video_sec += rsec
            total_candidates += n_cand
            total_rejects.update(rej)
            res_kept[res_str] += len(kept)
            all_clips.extend(kept)
            if done % 20 == 0 or done == len(jobs):
                print(
                    f"[SHOFO-KAGGLE] {done}/{len(jobs)} videos -> kept {len(all_clips)}/{total_candidates} "
                    f"({sum(c['meta']['durationSec'] for c in all_clips) / 60.0:.1f} min) "
                    f"elapsed={(time.time() - t0) / 60.0:.1f}m rejects={dict(total_rejects)}",
                    flush=True,
                )

    all_clips.sort(key=lambda c: c["key"])
    train_clips = [c for c in all_clips if c["meta"]["split"] == "shofo_train"]
    if {str(c["meta"]["video_id"]) for c in train_clips} & dev_ids:
        raise RuntimeError("Train shard leaked a held-out shofo_dev video_id!")

    tar_path = WORK_DIR / TAR_NAME
    with tarfile.open(tar_path, "w:") as arch:
        for clip in all_clips:
            buf = io.BytesIO()
            np.save(buf, clip["arr"])
            for suffix, payload in (
                (".roi.npy", buf.getvalue()),
                (".txt", clip["text"].encode("utf-8")),
                (".json", json.dumps(clip["meta"]).encode("utf-8")),
            ):
                ti = tarfile.TarInfo(name=clip["key"] + suffix)
                ti.size = len(payload)
                arch.addfile(ti, io.BytesIO(payload))

    accepted_sec = sum(c["meta"]["durationSec"] for c in all_clips)
    report = {
        "createdAt": datetime.now().isoformat(timespec="seconds"),
        "startIndex": START_INDEX,
        "endIndex": END_INDEX,
        "videosProcessed": len(selected),
        "acceptedUtterances": len(all_clips),
        "candidateUtterances": total_candidates,
        "acceptRatePct": round(100.0 * len(all_clips) / max(total_candidates, 1), 2),
        "acceptedMinutes": round(accepted_sec / 60.0, 2),
        "trainSpeakers": len({c["meta"]["speaker_id"] for c in train_clips}),
        "medianMouthWidthPx": round(
            float(np.median([c["meta"]["medianMouthWidthPx"] for c in all_clips])) if all_clips else 0.0, 1
        ),
        "keptByResolution": dict(res_kept),
        "rejectBreakdown": dict(total_rejects),
        "tarMB": round(tar_path.stat().st_size / 1e6, 2),
        "elapsedMin": round((time.time() - t0) / 60.0, 2),
    }
    rp = WORK_DIR / f"{Path(TAR_NAME).stem}_report.json"
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)

    api = HfApi(token=token)
    api.create_repo(HF_PILOT_DATASET, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(tar_path),
        path_in_repo=TAR_NAME,
        repo_id=HF_PILOT_DATASET,
        repo_type="dataset",
        commit_message=f"Kaggle CPU extract {TAR_NAME} ({len(all_clips)} utterances, {accepted_sec / 60:.1f} min)",
    )
    api.upload_file(
        path_or_fileobj=str(rp),
        path_in_repo=f"{Path(TAR_NAME).stem}_report.json",
        repo_id=HF_PILOT_DATASET,
        repo_type="dataset",
        commit_message=f"Kaggle CPU report for {TAR_NAME}",
    )
    print(f"[SHOFO-KAGGLE] DONE! Uploaded {TAR_NAME} privately to {HF_PILOT_DATASET}", flush=True)


if __name__ == "__main__":
    main()
