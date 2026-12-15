"""Harvest unseen public English whisper, lip-reading & webcam talking-head videos via yt-dlp.

Downloads compact <=480p mp4 + English subtitles into `.local/unseen_raw/` (gitignored),
extracts phrase-level stabilized 96x96 grayscale mouth+jaw crops at 25 FPS via MediaPipe
FaceMesh, filters out missing/static/blurry/off-axis segments, packs them into LRS3-compatible
`.tar` shards, and optionally uploads to private HuggingFace dataset
`alisharjeell/silent-whisper-v2-unseen-web` for SW 2 visual fine-tuning & unseen-domain eval.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import HfApi

from lipreader.assets import ROOT
from lipreader.model import FPS
from lipreader.vision import Tracker

DATA = ROOT / ".local" / "unseen_web"
HF_UNSEEN_DATASET = "alisharjeell/silent-whisper-v2-unseen-web"
CROP_SIDE = 96

# Diverse real-world unseen speakers outside LRS3 TED talks:
#   whisper: real whispered English close-up speech
#   lipread: frontal lip-reading & articulation practice
#   webcam:  conversational coding/tech talking-head webcams (fast 200+ WPM + domain vocab)
DEFAULT_SOURCES: list[tuple[str, str]] = [
    ("Hf06f8N0AW8", "whisper"),
    ("WhPOwCDf_KE", "whisper"),
    ("LmvpCSvm1qY", "lipread"),
    ("9NT1_xW7Dhg", "lipread"),
    ("PmHHVaYbNmY", "lipread"),
    ("oshQg1uSRvg", "webcam"),
    ("ya6520zh4pQ", "webcam"),
    ("sJYBs5CLywk", "webcam"),
    ("AGrh9X0eU8I", "webcam"),
]

TIME_RE = re.compile(
    r"(?P<h1>\d+):(?P<m1>\d+):(?P<s1>\d+\.\d+)\s*-->\s*(?P<h2>\d+):(?P<m2>\d+):(?P<s2>\d+\.\d+)"
)
TAG_RE = re.compile(r"<[^>]+>|\[[^\]]+\]|\([^)]+\)")
WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str


def _to_sec(h: str, m: str, s: str) -> float:
    return int(h) * 3600.0 + int(m) * 60.0 + float(s)


def parse_vtt(vtt_path: Path) -> list[Cue]:
    """Parse VTT captions into non-overlapping clean English phrase cues (1.2s - 7.5s)."""
    raw_cues: list[Cue] = []
    lines = vtt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    i = 0
    while i < len(lines):
        m = TIME_RE.search(lines[i])
        if not m:
            i += 1
            continue
        start = _to_sec(m.group("h1"), m.group("m1"), m.group("s1"))
        end = _to_sec(m.group("h2"), m.group("m2"), m.group("s2"))
        i += 1
        text_lines = []
        while i < len(lines) and lines[i].strip():
            text_lines.append(lines[i].strip())
            i += 1
        joined = TAG_RE.sub(" ", " ".join(text_lines))
        words = WORD_RE.findall(joined.lower().replace("’", "'"))
        clean = " ".join(words)
        if clean and end > start + 0.35:
            raw_cues.append(Cue(start, end, clean))

    # Deduplicate YouTube rolling auto-captions & merge short adjacent cues into 1.5-6.5s phrases
    deduped: list[Cue] = []
    for cue in raw_cues:
        if deduped and (
            cue.text == deduped[-1].text
            or cue.text in deduped[-1].text
            or deduped[-1].text in cue.text
        ):
            # Keep the longer overlapping version
            if len(cue.text) > len(deduped[-1].text):
                deduped[-1] = Cue(deduped[-1].start, max(deduped[-1].end, cue.end), cue.text)
            continue
        deduped.append(cue)

    merged: list[Cue] = []
    for cue in deduped:
        if (
            merged
            and cue.start - merged[-1].end <= 0.35
            and cue.end - merged[-1].start <= 6.2
            and len((merged[-1].text + " " + cue.text).split()) <= 18
        ):
            merged[-1] = Cue(merged[-1].start, cue.end, f"{merged[-1].text} {cue.text}")
        else:
            merged.append(cue)

    return [
        c
        for c in merged
        if 1.1 <= (c.end - c.start) <= 7.8 and 3 <= len(c.text.split()) <= 22
    ]


def download_video(video_id: str, out_dir: Path) -> tuple[Path | None, Path | None]:
    out_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://www.youtube.com/watch?v={video_id}"
    tmpl = str(out_dir / f"{video_id}.%(ext)s")
    existing_mp4 = out_dir / f"{video_id}.mp4"
    existing_vtt = next(iter(sorted(out_dir.glob(f"{video_id}*.vtt"))), None)
    if existing_mp4.is_file() and existing_vtt is not None:
        return existing_mp4, existing_vtt

    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        "--extractor-args",
        "youtube:player_client=android,tv_embedded,web",
        "-f",
        "bestvideo[height<=480][ext=mp4]/best[height<=480][ext=mp4]/best[height<=480]",
        "--write-sub",
        "--write-auto-sub",
        "--sub-lang",
        "en",
        "--sub-format",
        "vtt",
        "-o",
        tmpl,
        url,
    ]
    subprocess.run(cmd, check=False)
    mp4 = next(
        iter(
            sorted(
                p
                for p in out_dir.glob(f"{video_id}.*")
                if p.suffix.lower() in {".mp4", ".webm", ".mkv"}
            )
        ),
        None,
    )
    vtt = next(iter(sorted(out_dir.glob(f"{video_id}*.vtt"))), None)
    return mp4, vtt


def crop_96(tracker: Tracker, frame: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Extract stabilized 96x96 grayscale mouth+jaw crop and eye distance."""
    pts = tracker.landmarks(frame)
    if pts is None:
        return None
    left, right = pts[[33, 133]].mean(axis=0), pts[[362, 263]].mean(axis=0)
    eyes = right - left
    dist = float(np.linalg.norm(eyes))
    if dist < 24.0:
        return None
    # Reject extreme profile views (nose tip far off eye midpoint)
    eye_mid = 0.5 * (left + right)
    nose = pts[2]
    if abs(float(nose[0] - eye_mid[0])) > dist * 0.42:
        return None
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
    transform = np.column_stack((rot, [CROP_SIDE / 2, CROP_SIDE / 2 + 4] - rot @ center))
    patch = cv2.warpAffine(frame, transform, (CROP_SIDE, CROP_SIDE))
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return gray, dist


def extract_clips(
    video_path: Path,
    cues: list[Cue],
    video_id: str,
    domain: str,
    max_clips: int = 80,
) -> list[tuple[str, np.ndarray, str, dict]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    tracker = Tracker()
    results = []

    try:
        for cue_idx, cue in enumerate(cues):
            if len(results) >= max_clips:
                break
            t_start = max(0.0, cue.start - 0.12)
            t_end = cue.end + 0.12
            n_target = round((t_end - t_start) * FPS)
            if not (24 <= n_target <= 210):
                continue

            tracker.reset()
            cap.set(cv2.CAP_PROP_POS_MSEC, t_start * 1000.0)
            crops: list[np.ndarray] = []
            missed = 0
            step_t = t_start
            # Read sequential frames and resample cleanly to 25 Hz
            cur_frame_idx = round(t_start * src_fps)
            while len(crops) < n_target:
                want_idx = round(step_t * src_fps)
                frame = None
                while cur_frame_idx <= want_idx:
                    ok, frm = cap.read()
                    if not ok:
                        frame = None
                        break
                    frame = frm
                    cur_frame_idx += 1
                if frame is None:
                    break
                got = crop_96(tracker, frame)
                if got is None:
                    missed += 1
                    if missed > max(4, n_target // 8):
                        break
                    if crops:
                        crops.append(crops[-1])
                else:
                    crops.append(got[0])
                step_t += 1.0 / FPS

            if len(crops) < max(20, int(n_target * 0.85)):
                continue
            arr = np.stack(crops).astype(np.uint8)
            # Filter out static title cards or dark blank screens
            temporal_diff = float(np.abs(np.diff(arr.astype(np.float32), axis=0)).mean())
            if temporal_diff < 1.8 or float(arr.std()) < 16.0:
                continue

            key = f"{video_id}_{cue_idx:04d}"
            meta = {
                "prompt_id": key,
                "session_key": f"yt_{video_id}",
                "lang": "en",
                "fps": FPS,
                "source": "unseen_web",
                "domain": domain,
                "temporal_diff": round(temporal_diff, 2),
            }
            results.append((key, arr, cue.text, meta))
    finally:
        cap.release()
        tracker.close()
    return results


def write_tar_shard(clips: list[tuple[str, np.ndarray, str, dict]], tar_path: Path) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:") as arch:
        for key, arr, text, meta in clips:
            npy_buf = io.BytesIO()
            np.save(npy_buf, arr)
            for suffix, payload in (
                (".roi.npy", npy_buf.getvalue()),
                (".txt", text.encode("utf-8")),
                (".json", json.dumps(meta).encode("utf-8")),
            ):
                info = tarfile.TarInfo(name=key + suffix)
                info.size = len(payload)
                arch.addfile(info, io.BytesIO(payload))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-per-video", type=int, default=65)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    raw_dir = DATA / "raw"
    all_clips: list[tuple[str, np.ndarray, str, dict]] = []
    for vid_id, domain in DEFAULT_SOURCES:
        print(f"[HARVEST] Fetching {vid_id} ({domain})...", flush=True)
        mp4, vtt = download_video(vid_id, raw_dir)
        if not mp4 or not vtt:
            print(f"[HARVEST] Skipped {vid_id} (missing video or English subtitles)", flush=True)
            continue
        cues = parse_vtt(vtt)
        clips = extract_clips(mp4, cues, vid_id, domain, max_clips=args.max_per_video)
        all_clips.extend(clips)
        print(
            f"[HARVEST] {vid_id} ({domain}): {len(cues)} cues -> {len(clips)} verified 96x96 mouth clips (total={len(all_clips)})",
            flush=True,
        )

    if not all_clips:
        raise RuntimeError("No clips extracted")

    shard_path = DATA / "unseen_web_shard0.tar"
    write_tar_shard(all_clips, shard_path)
    print(f"[HARVEST] Wrote {shard_path} ({len(all_clips)} clips, {shard_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    if args.upload:
        api = HfApi()
        api.create_repo(HF_UNSEEN_DATASET, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(shard_path),
            path_in_repo="unseen_web_shard0.tar",
            repo_id=HF_UNSEEN_DATASET,
            repo_type="dataset",
            commit_message=f"upload {len(all_clips)} unseen whisper/lipread/webcam clips",
        )
        print(f"[HF] Uploaded unseen_web_shard0.tar to {HF_UNSEEN_DATASET}", flush=True)


if __name__ == "__main__":
    main()
