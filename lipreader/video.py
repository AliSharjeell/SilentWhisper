"""Decode only video frames and sample by presentation time on one uniform 25 Hz clock."""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .model import FPS, MAX_FRAMES
from .vision import Mouth, Tracker


@dataclass(frozen=True)
class SampleTick:
    timestamp: float
    frame: Any
    duplicate: bool = False
    discontinuity: bool = False


class UniformSampler:
    """Select nearest frames on a uniform monotonic clock, bounding repeats across gaps.

    Shared by live capture, file replay, and the SFT lab recorder so every path samples at the
    exact same 25 Hz rate and records duplicates and camera stalls explicitly.
    """

    def __init__(self, fps: float = FPS, gap_threshold: float = 0.3):
        self.fps = float(fps)
        self.period = 1.0 / self.fps
        self.gap_threshold = float(gap_threshold)
        self.reset()

    def reset(self) -> None:
        self._last: tuple[float, Any] | None = None
        self._last_emitted_id: int | None = None
        self._tick = 0.0
        self.source_frames = 0
        self.emitted_samples = 0
        self.duplicates = 0
        self.discontinuities = 0
        self._first_time: float | None = None
        self._last_time: float | None = None

    @property
    def source_fps(self) -> float:
        if self.source_frames < 2 or self._first_time is None or self._last_time is None:
            return 0.0
        dt = self._last_time - self._first_time
        return (self.source_frames - 1) / dt if dt > 1e-6 else 0.0

    def push(self, timestamp: float, frame: Any) -> list[SampleTick]:
        """Accept one monotonic source frame and emit 0+ uniform 25 Hz ticks."""
        t = float(timestamp)
        self.source_frames += 1
        if self._first_time is None:
            self._first_time = t
        self._last_time = t

        out: list[SampleTick] = []
        if self._last is None or (t - self._last[0]) > self.gap_threshold:
            if self._last is not None:
                self.discontinuities += 1
                out.append(SampleTick(t, None, duplicate=False, discontinuity=True))
            self._tick = t
            self._last_emitted_id = None
        else:
            midpoint = (t + self._last[0]) / 2.0
            last_frame = self._last[1]
            frame_id = id(last_frame)
            while self._tick < midpoint:
                is_dup = self._last_emitted_id == frame_id
                if is_dup:
                    self.duplicates += 1
                self._last_emitted_id = frame_id
                self.emitted_samples += 1
                out.append(SampleTick(self._tick, last_frame, duplicate=is_dup))
                self._tick += self.period
        self._last = (t, frame)
        return out

    def flush(self) -> list[SampleTick]:
        """Emit the final buffered source frame if it lies within half a tick of the clock."""
        if self._last is None:
            return []
        t, frame = self._last
        self._last = None
        if self._tick <= t + 0.5 * self.period:
            frame_id = id(frame)
            is_dup = self._last_emitted_id == frame_id
            if is_dup:
                self.duplicates += 1
            self._last_emitted_id = frame_id
            self.emitted_samples += 1
            return [SampleTick(self._tick, frame, duplicate=is_dup)]
        return []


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
    sampler = UniformSampler(fps=FPS)
    for time, frame in source:
        for tick in sampler.push(time, frame):
            yield tick.timestamp, tick.frame
    for tick in sampler.flush():
        yield tick.timestamp, tick.frame


def extract(path: Path) -> list[Mouth | None]:
    tracker = Tracker()
    try:
        samples = islice(sample(frames(path)), MAX_FRAMES + 1)
        return [tracker.track(frame) if frame is not None else None for _, frame in samples]
    finally:
        tracker.close()
