"""Decode only video frames and sample by presentation time."""

from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

from .model import FPS, MAX_FRAMES
from .vision import Mouth, Tracker


def frames(path: Path) -> Iterator[tuple[float, np.ndarray]]:
    camera = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not camera.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    rate = camera.get(cv2.CAP_PROP_FPS) or FPS
    previous = -1.0
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            time = camera.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if time <= previous:
                time = previous + 1 / rate
            yield time, frame
            previous = time
    finally:
        camera.release()


def sample(
    source: Iterator[tuple[float, np.ndarray]],
) -> Iterator[tuple[float, np.ndarray | None]]:
    """Select nearest frames on a uniform clock, bounding repeats across gaps."""
    last = None
    tick = 0
    for time, frame in source:
        if last is None or time - last[0] > 0.3:
            if last is not None:
                yield time, None
            tick = time
        else:
            while tick < (time + last[0]) / 2:
                yield tick, last[1]
                tick += 1 / FPS
        last = time, frame
    if last is not None and tick <= last[0] + 0.5 / FPS:
        yield tick, last[1]


def extract(path: Path) -> list[Mouth | None]:
    tracker = Tracker()
    try:
        samples = islice(sample(frames(path)), MAX_FRAMES + 1)
        return [tracker.track(frame) if frame is not None else None for _, frame in samples]
    finally:
        tracker.close()
