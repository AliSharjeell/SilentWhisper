"""Run visual and faint-whisper decoding off the capture thread with ordered finals."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from threading import Condition, Thread
from time import perf_counter

from .av_fusion import AVFusionSession
from .faint_whisper import FaintWhisperASR
from .language import English
from .model import Reader
from .stream import Prediction, Window


@dataclass(frozen=True)
class TraceEvent:
    """Opt-in metadata-only trace record (never stores transcripts, frames, audio, or titles)."""

    session_id: int
    segment_id: int
    window_id: int
    abs_start: int
    abs_stop: int
    own_start: int
    own_stop: int
    final: bool
    queue_ms: float
    decode_ms: float
    branch: str
    fallback_reason: str
    dropped_drafts: int


@dataclass(frozen=True)
class Caption:
    prediction: Prediction
    final: bool
    elapsed: float
    at: float
    session_id: int = 0
    segment_id: int = 0
    window_id: int = 0
    abs_start: int = 0
    abs_stop: int = 0
    utterance_end: bool = True


class Decoder:
    def __init__(
        self,
        reader: Reader,
        emit: Callable[[Caption], None],
        english: English | None,
        *,
        whisper_asr: FaintWhisperASR | None = None,
        av_fusion: AVFusionSession | None = None,
        session_id: int = 0,
        trace: Callable[[TraceEvent], None] | None = None,
        max_queue: int = 8,
    ):
        self.reader = reader
        self.english = english
        self.whisper_asr = whisper_asr
        self.av_fusion = av_fusion
        self.emit = emit
        self.session_id = session_id
        self.trace = trace
        self.max_queue = max_queue
        self.queue = deque()
        self.ready = Condition()
        self.closed = False
        self.cancelled = False
        self.failure = None
        self.dropped_drafts = 0
        self.thread = Thread(target=self._run, daemon=True, name="CTC")
        self.thread.start()

    @property
    def queue_depth(self) -> int:
        with self.ready:
            return len(self.queue)

    def submit(self, window: Window, at: float):
        with self.ready:
            if self.failure:
                raise self.failure
            if self.closed or self.cancelled:
                return
            # Replace stale drafts first; never silently drop a final window.
            if not window.final and len(self.queue) >= max(2, self.max_queue // 2):
                # Under load, shed pending drafts to protect ordered finals.
                kept = deque()
                for item in self.queue:
                    if item[0].final:
                        kept.append(item)
                    else:
                        self.dropped_drafts += 1
                self.queue = kept
            elif self.queue and not self.queue[-1][0].final:
                self.queue.pop()
                self.dropped_drafts += 1
            if len(self.queue) >= self.max_queue:
                if not window.final:
                    self.dropped_drafts += 1
                    return
                raise RuntimeError(
                    "Decoder fell behind. Close other CPU-heavy apps and retry."
                )
            self.queue.append((window, at, perf_counter()))
            self.ready.notify()

    def _recognize(self, window: Window) -> Prediction:
        if isinstance(window, Window) and (self.whisper_asr is not None or self.av_fusion is not None):
            return window.recognize(
                self.reader,
                self.english,
                whisper_asr=self.whisper_asr,
                av_fusion=self.av_fusion,
            )
        return window.recognize(self.reader, self.english)

    def _run(self):
        try:
            while True:
                with self.ready:
                    self.ready.wait_for(lambda: self.queue or self.closed or self.cancelled)
                    if self.cancelled or not self.queue:
                        return
                    window, at, submitted = self.queue.popleft()
                    dropped = self.dropped_drafts
                started = perf_counter()
                queue_ms = (started - submitted) * 1000.0
                prediction = self._recognize(window)
                finished = perf_counter()
                decode_ms = (finished - started) * 1000.0
                with self.ready:
                    if self.cancelled:
                        return
                caption = Caption(
                    prediction,
                    window.final,
                    finished - submitted,
                    at,
                    session_id=self.session_id,
                    segment_id=getattr(window, "segment_id", 0),
                    window_id=getattr(window, "window_id", 0),
                    abs_start=getattr(window, "abs_start", 0),
                    abs_stop=getattr(window, "abs_stop", None) or 0,
                    utterance_end=getattr(window, "utterance_end", True),
                )
                if self.trace is not None:
                    self.trace(
                        TraceEvent(
                            session_id=self.session_id,
                            segment_id=caption.segment_id,
                            window_id=caption.window_id,
                            abs_start=caption.abs_start,
                            abs_stop=caption.abs_stop,
                            own_start=getattr(window, "own_abs_start", 0),
                            own_stop=getattr(window, "own_abs_stop", 0),
                            final=window.final,
                            queue_ms=round(queue_ms, 2),
                            decode_ms=round(decode_ms, 2),
                            branch=getattr(prediction, "branch", "ctc"),
                            fallback_reason=getattr(prediction, "fallback_reason", ""),
                            dropped_drafts=dropped,
                        )
                    )
                self.emit(caption)
        except Exception as exc:  # noqa: BLE001 - re-raised on the capture thread
            self.failure = exc

    def cancel(self):
        """Discard pending work immediately and prevent late emissions from this session."""
        with self.ready:
            self.cancelled = True
            self.closed = True
            self.queue.clear()
            self.ready.notify_all()
        self.thread.join()

    def close(self):
        with self.ready:
            self.closed = True
            self.ready.notify_all()
        self.thread.join()
        if self.failure and not self.cancelled:
            raise self.failure
