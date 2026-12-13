"""Read video-only crops in place. Never unpack an archive into the workspace."""

import hashlib
import io
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lipreader.model import FPS, SIDE


@dataclass
class Clip:
    key: str
    group: str
    frames: np.ndarray
    label: str

    @property
    def split(self):
        if self.group == "benchmark":
            return "test"
        if self.group.startswith("whisper/"):
            return self.group.split("/")[-1]
        # Keep all clips from the same source talk together.
        bucket = int(hashlib.sha256(self.group.encode()).hexdigest()[:8], 16) % 10
        return "dev" if bucket == 0 else "train"


def center(frames: np.ndarray):
    if frames.dtype != np.uint8 or frames.ndim != 3 or frames.shape[1:] != (96, 96):
        raise ValueError("Expected grayscale 96 x 96 video")
    start = (96 - SIDE) // 2
    return frames[:, start : start + SIDE, start : start + SIDE]


def talks(path: Path):
    with tarfile.open(path, "r:") as archive:
        while first := archive.next():
            parts = [first, archive.next(), archive.next()]
            key = first.name.split(".")[0]
            for member, suffix in zip(parts, (".roi.npy", ".txt", ".json"), strict=True):
                if (
                    not member
                    or not member.isfile()
                    or member.size > 20_000_000
                    or member.name != key + suffix
                ):
                    raise ValueError(f"Bad clip record at {key}")
            pixels, text, metadata = [archive.extractfile(m).read() for m in parts]
            info = json.loads(metadata)
            if info["lang"] != "en" or info["fps"] != FPS or info["source"] != "lrs3":
                raise ValueError("Only English LRS3 crops at 25 Hz are supported")
            frames = center(np.load(io.BytesIO(pixels), allow_pickle=False))
            if 12 <= len(frames) <= 250:
                yield Clip(info["prompt_id"], info["session_key"], frames, text.decode().strip())


def silent(path: Path):
    # Some contributors corrected a caption several times. Keep the last annotation.
    unique = {}
    for item in sorted(path.glob("*.npz")):
        annotation = json.loads(item.with_suffix(".json").read_text(encoding="utf-8"))
        with np.load(item, allow_pickle=False) as data:
            frames = center(data["crops"])
        if annotation["fps"] != FPS or annotation["frames"] != len(frames):
            raise ValueError("Inconsistent webcam clip")
        key = hashlib.sha256(frames.tobytes()).hexdigest()
        unique[key] = Clip(key, "heard", frames, annotation["text"])
    yield from unique.values()
