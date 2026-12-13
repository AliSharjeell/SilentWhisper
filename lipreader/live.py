"""Connect the 25 Hz tracking loop to asynchronous English captions."""

from collections import deque
from collections.abc import Callable
from pathlib import Path
from threading import Event

import numpy as np

from .camera import WarmCamera, replay, webcam
from .language import English
from .model import Reader
from .stream import Segmenter
from .video import sample
from .vision import Mouth, Tracker
from .worker import Caption, Decoder

Preview = Callable[[np.ndarray, Mouth | None, bool, float], None]


def listen(
    reader: Reader,
    english: English | None,
    emit: Callable[[Caption], None],
    stop: Event,
    camera: int = 0,
    video: Path | None = None,
    preview: Preview | None = None,
    threshold: float = 0.032,
    whisper: Callable[[], bool] | None = None,
    tracker: Tracker | None = None,
    camera_pool: WarmCamera | None = None,
    keep_camera: bool = False,
):
    owned_tracker = tracker is None
    if tracker is None:
        tracker = Tracker()
    else:
        tracker.reset()
    detector = Segmenter(threshold=threshold)
    decoder = Decoder(reader, emit, english)
    if video is not None:
        source = replay(video, stop)
    elif camera_pool is not None:
        source = camera_pool.stream(camera, stop, keep_open=keep_camera)
    else:
        source = webcam(camera, stop)
    times = deque(maxlen=31)
    rate = 0.0
    timestamp = 0.0

    def timed_frames():
        nonlocal rate
        for stamp, frame in source:
            times.append(stamp)
            if len(times) > 2 and times[-1] > times[0]:
                rate = (len(times) - 1) / (times[-1] - times[0])
            yield stamp, frame

    try:
        for timestamp, frame in sample(timed_frames()):
            if stop.is_set():
                break
            if whisper is not None:
                detector.whisper = whisper()
            if frame is None:
                window = detector.finish()
            else:
                mouth = tracker.track(frame)
                window = detector.step(mouth)
                if preview:
                    preview(frame, mouth, detector.active, rate)
            if window:
                decoder.submit(window, timestamp)
        window = detector.finish()
        if window:
            decoder.submit(window, timestamp)
    finally:
        source.close()
        if owned_tracker:
            tracker.close()
        decoder.close()
