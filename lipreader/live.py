"""Connect the 25 Hz tracking loop to asynchronous English captions (off-thread Whisper)."""

from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import perf_counter

import numpy as np

from .av_fusion import AVFusionSession
from .camera import WarmCamera, replay, webcam
from .faint_whisper import FaintWhisperASR, FaintWhisperMonitor
from .language import English
from .model import FPS, Reader
from .stream import DEFAULT_POLICY, Segmenter, Window
from .video import sample
from .vision import Mouth, Tracker
from .worker import Caption, Decoder, TraceEvent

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
    faint_whisper: bool = False,
    microphone: str = "",
    *,
    cancel: Event | None = None,
    session_id: int = 0,
    policy: str = DEFAULT_POLICY,
    trace: Callable[[TraceEvent], None] | None = None,
    on_status: Callable[[str], None] | None = None,
    mic_monitor: FaintWhisperMonitor | None = None,
    whisper_asr: FaintWhisperASR | None = None,
    av_fusion: AVFusionSession | None = None,
    frame_source: Iterator[tuple[float, np.ndarray]] | None = None,
    clock: Callable[[], float] = perf_counter,
):
    owned_tracker = tracker is None
    if tracker is None:
        tracker = Tracker()
    else:
        tracker.reset()

    owned_mic = False
    mic: FaintWhisperMonitor | None = None
    if faint_whisper:
        if mic_monitor is not None:
            mic = mic_monitor
        elif video is None and frame_source is None:
            candidate = FaintWhisperMonitor(device=microphone or None, clock=clock)
            if candidate.start():
                mic = candidate
                owned_mic = True
            elif on_status is not None:
                on_status("Microphone unavailable. Switched to camera-only dictation.")

    asr = whisper_asr if whisper_asr is not None else (FaintWhisperASR() if mic is not None else None)
    fusion = av_fusion if av_fusion is not None else (AVFusionSession() if mic is not None else None)
    detector = Segmenter(threshold=threshold, policy=policy)
    decoder = Decoder(
        reader,
        emit,
        english,
        whisper_asr=asr,
        av_fusion=fusion,
        session_id=session_id,
        trace=trace,
    )

    owned_source = frame_source is None
    if frame_source is not None:
        source = frame_source
    elif video is not None:
        source = replay(video, stop)
    elif camera_pool is not None:
        source = camera_pool.stream(camera, stop, keep_open=keep_camera)
    else:
        source = webcam(camera, stop)

    times = deque(maxlen=31)
    rate = 0.0
    timestamp = 0.0
    mono_origin: float | None = None

    def timed_frames():
        nonlocal rate, mono_origin
        for stamp, frame in source:
            # Map relative camera timestamps onto the shared monotonic clock used by audio.
            if frame_source is None and video is None:
                if mono_origin is None:
                    mono_origin = float(clock()) - float(stamp)
                mono_stamp = mono_origin + float(stamp)
            else:
                mono_stamp = float(stamp)
            times.append(mono_stamp)
            if len(times) > 2 and times[-1] > times[0]:
                rate = (len(times) - 1) / (times[-1] - times[0])
            yield mono_stamp, frame

    def attach_audio_slice(window: Window) -> Window:
        """Copy only the bounded PCM slice on the capture thread; run Whisper on the worker."""
        if mic is None or not window.final:
            return window
        valid_mask: np.ndarray | None = None
        if window.start_time is not None and window.end_time is not None:
            pcm, valid_mask = mic.snapshot_interval(window.start_time, window.end_time)
            if pcm.size == 0:
                duration = max(0.35, len(window.crops) / float(FPS))
                pcm = mic.snapshot(duration)
                valid_mask = None
        else:
            duration = max(0.35, len(window.crops) / float(FPS))
            pcm = mic.snapshot(duration)
        return replace(window, audio_pcm=pcm, audio_valid=valid_mask)

    try:
        for timestamp, frame in sample(timed_frames()):
            if stop.is_set() or (cancel is not None and cancel.is_set()):
                break
            if whisper is not None:
                detector.whisper = whisper()
            if frame is None:
                window = detector.finish()
            else:
                mouth = tracker.track(frame)
                window = detector.step(mouth, timestamp=timestamp)
                if preview:
                    preview(frame, mouth, detector.active, rate)
            if window:
                decoder.submit(attach_audio_slice(window), timestamp)
        if cancel is not None and cancel.is_set():
            decoder.cancel()
        else:
            window = detector.finish()
            if window:
                decoder.submit(attach_audio_slice(window), timestamp)
    finally:
        if owned_mic and mic is not None:
            mic.close()
        if owned_source and hasattr(source, "close"):
            source.close()
        if owned_tracker:
            tracker.close()
        if cancel is not None and cancel.is_set():
            decoder.cancel()
        else:
            decoder.close()
