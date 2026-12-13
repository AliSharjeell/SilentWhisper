"""Extract anonymous mouth patches at 25 Hz. Audio never enters this operation."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from lipreader.model import FPS
from lipreader.video import frames, sample
from lipreader.vision import Tracker


def extract(source: Path, stride: int = 1):
    cv2.setNumThreads(1)
    tracker = Tracker()
    patches = []
    shapes = []
    target = source.with_suffix(".npz")
    start = None
    pending = []
    previous = None

    def emit(frame, points):
        mouth = tracker.crop(frame, points) if points is not None else None
        patches.append(mouth.image if mouth else np.zeros((88, 88), np.uint8))
        shapes.append(mouth.shape if mouth else np.full(5, np.nan))

    try:
        for i, (stamp, frame) in enumerate(sample(frames(source))):
            if start is None:
                start = stamp
            if abs(stamp - start - i / FPS) > 0.06 or frame is None:
                raise ValueError("Unstable source clock. Resample this video before extraction.")
            if i % stride:
                pending.append(frame)
                continue
            current = tracker.landmarks(frame)
            for j, image in enumerate(pending, 1):
                points = None
                if previous is not None and current is not None:
                    points = previous + (current - previous) * (j / stride)
                emit(image, points)
            pending.clear()
            emit(frame, current)
            previous = current
            if i % (500 * stride) == 0:
                print(f"{source.stem}: processed {i // FPS}s", flush=True)
        for image in pending:
            emit(image, previous)
    finally:
        tracker.close()
    np.savez(target, images=np.stack(patches), ratios=np.stack(shapes), offset=start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--stride", type=int, choices=[1, 2, 3, 4], default=1)
    args = parser.parse_args()
    extract(args.source, args.stride)
