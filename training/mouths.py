"""Extract anonymous mouth patches at 25 Hz. Audio never enters this operation."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from lipreader.model import FPS
from lipreader.video import frames, sample
from lipreader.vision import Tracker


def extract(source: Path):
    cv2.setNumThreads(1)
    tracker = Tracker()
    patches = []
    shapes = []
    target = source.with_suffix(".npz")
    start = None
    try:
        for stamp, frame in sample(frames(source)):
            if start is None:
                start = stamp
            if abs(stamp - start - len(patches) / FPS) > 0.06 or frame is None:
                raise ValueError("Unstable source clock. Resample this video before extraction.")
            mouth = tracker.track(frame)
            patches.append(mouth.image if mouth else np.zeros((88, 88), np.uint8))
            shapes.append(mouth.shape if mouth else np.full(5, np.nan))
            if len(patches) % 1000 == 0:
                print(f"{source.stem}: processed {len(patches) // FPS}s", flush=True)
    finally:
        tracker.close()
    np.savez(target, images=np.stack(patches), ratios=np.stack(shapes), offset=start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    extract(parser.parse_args().source)
