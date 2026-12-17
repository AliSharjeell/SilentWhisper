"""Harvest real unseen silent laptop-webcam & confusable-homophene video corpora from HuggingFace.

Sources (100% outside LRS3 TED talks — real silent laptop-webcam articulation!):
  1. eschmechel/stormhacks-lipread-recordings (239 real silent webcam sentences, speakers p1/p2/p3;
     p3 is strictly held out as unseen-speaker real silent-webcam test!)
  2. diddmstjr/confusable-100-lipreading (100 real webcam confusable-homophene recordings)

Extracts stabilized 96x96 grayscale mouth+jaw crops at 25 FPS via MediaPipe FaceMesh, packs
an LRS3-compatible `.tar` shard, and uploads to private HF dataset
`alisharjeell/silent-whisper-v2-unseen-web`.
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import HfApi, hf_hub_download

from lipreader.assets import ROOT
from lipreader.model import FPS
from lipreader.video import UniformSampler
from lipreader.vision import Tracker
from training.v4_contracts import content_hash

DATA = ROOT / ".local" / "unseen_silent"
HF_UNSEEN_DATASET = "alisharjeell/silent-whisper-v2-unseen-web"
CROP_SIDE = 96


def crop_96(tracker: Tracker, frame: np.ndarray) -> np.ndarray | None:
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
    transform = np.column_stack((rot, [CROP_SIDE / 2, CROP_SIDE / 2 + 4] - rot @ center))
    patch = cv2.warpAffine(frame, transform, (CROP_SIDE, CROP_SIDE))
    return cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)


def video_to_crops_25fps(video_path: Path, tracker: Tracker, max_frames: int = 1500) -> np.ndarray | None:
    """Sample source video by monotonic presentation time at true 25 Hz (never squashing duration)."""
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
                t = (0.0 if previous_t < 0.0 else previous_t + 1.0 / src_fps)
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
    crops: list[np.ndarray] = []
    missed = 0
    for frm in sampled_frames:
        c = crop_96(tracker, frm)
        if c is None:
            missed += 1
            if missed > max(5, len(sampled_frames) // 6):
                return None
            if crops:
                crops.append(crops[-1])
        else:
            crops.append(c)

    if len(crops) < 12:
        return None
    return np.stack(crops).astype(np.uint8)


def harvest_stormhacks(tracker: Tracker) -> list[tuple[str, np.ndarray, str, dict]]:
    repo = "eschmechel/stormhacks-lipread-recordings"
    api = HfApi()
    files = api.list_repo_files(repo, repo_type="dataset")
    txt_set = {f for f in files if f.endswith(".txt")}
    vids = sorted(f for f in files if f.endswith((".mkv", ".mp4")))
    out = []
    for i, vf in enumerate(vids, 1):
        stem_txt = str(Path(vf).with_suffix(".txt")).replace("\\", "/")
        if stem_txt not in txt_set:
            continue
        vp = Path(hf_hub_download(repo, vf, repo_type="dataset"))
        tp = Path(hf_hub_download(repo, stem_txt, repo_type="dataset"))
        text = tp.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        arr = video_to_crops_25fps(vp, tracker)
        if arr is None:
            continue
        spk = Path(vf).name.split("_")[0].lower()  # p1, p2, p3
        key = f"storm_{Path(vf).stem}"
        meta = {
            "prompt_id": key,
            "prompt_family": key,
            "session_key": f"storm_{spk}",
            "speaker": spk,
            "speaker_id": f"storm_{spk}",
            "session_id": f"storm_{spk}_s1",
            "camera_id": f"storm_{spk}_cam",
            "mode": "silent",
            "split": "silent_test" if spk == "p3" else "silent_train",
            "lang": "en",
            "fps": FPS,
            "source": "stormhacks_silent",
            "source_hash": content_hash(arr),
        }
        out.append((key, arr, text, meta))
        if i % 40 == 0:
            print(f"[STORMHACKS] Processed {i}/{len(vids)} -> kept {len(out)}", flush=True)
    print(f"[STORMHACKS] Done: {len(out)}/{len(vids)} real silent webcam clips!", flush=True)
    return out


def harvest_confusable(tracker: Tracker) -> list[tuple[str, np.ndarray, str, dict]]:
    repo = "diddmstjr/confusable-100-lipreading"
    api = HfApi()
    files = api.list_repo_files(repo, repo_type="dataset")
    folders = sorted({f.split("/")[0] for f in files if f.endswith("/video.mp4")})
    out = []
    for i, folder in enumerate(folders, 1):
        vp = Path(hf_hub_download(repo, f"{folder}/video.mp4", repo_type="dataset"))
        mp = Path(hf_hub_download(repo, f"{folder}/metadata.json", repo_type="dataset"))
        info = json.loads(mp.read_text(encoding="utf-8"))
        text = (info.get("text") or "").strip()
        if not text:
            continue
        arr = video_to_crops_25fps(vp, tracker)
        if arr is None:
            continue
        key = f"conf_{folder}"
        meta = {
            "prompt_id": key,
            "prompt_family": key,
            "session_key": "confusable_100",
            "speaker": "confusable_1",
            "speaker_id": "confusable_1",
            "session_id": "confusable_1_s1",
            "camera_id": "confusable_1_cam",
            "mode": "silent",
            "split": "silent_train",
            "lang": "en",
            "fps": FPS,
            "source": "confusable_100",
            "source_hash": content_hash(arr),
        }
        out.append((key, arr, text, meta))
        if i % 25 == 0:
            print(f"[CONFUSABLE] Processed {i}/{len(folders)} -> kept {len(out)}", flush=True)
    print(f"[CONFUSABLE] Done: {len(out)}/{len(folders)} confusable homophene clips!", flush=True)
    return out


def write_tar(clips: list[tuple[str, np.ndarray, str, dict]], tar_path: Path) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:") as arch:
        for key, arr, text, meta in clips:
            buf = io.BytesIO()
            np.save(buf, arr)
            for suffix, payload in (
                (".roi.npy", buf.getvalue()),
                (".txt", text.encode("utf-8")),
                (".json", json.dumps(meta).encode("utf-8")),
            ):
                ti = tarfile.TarInfo(name=key + suffix)
                ti.size = len(payload)
                arch.addfile(ti, io.BytesIO(payload))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    tracker = Tracker()
    try:
        clips = harvest_stormhacks(tracker) + harvest_confusable(tracker)
    finally:
        tracker.close()

    tar_path = DATA / "unseen_silent_webcam.tar"
    write_tar(clips, tar_path)
    print(f"[HARVEST-HF] Wrote {tar_path} ({len(clips)} clips, {tar_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    if args.upload:
        api = HfApi()
        api.create_repo(HF_UNSEEN_DATASET, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(tar_path),
            path_in_repo="unseen_silent_webcam.tar",
            repo_id=HF_UNSEEN_DATASET,
            repo_type="dataset",
            commit_message=f"upload {len(clips)} real unseen silent webcam & homophene clips",
        )
        print(f"[HF] Uploaded unseen_silent_webcam.tar to {HF_UNSEEN_DATASET}", flush=True)


if __name__ == "__main__":
    main()
