"""Run one model off the capture thread, skipping obsolete drafts under load."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from threading import Condition, Thread
from time import perf_counter

from .language import English
from .model import Reader
from .stream import Prediction, Window


@dataclass(frozen=True)
class Caption:
    prediction: Prediction
    final: bool
    elapsed: float
    at: float


class Decoder:
    def __init__(self, reader: Reader, emit: Callable[[Caption], None], english: English | None):
        self.reader = reader
        self.english = english
        self.emit = emit
        self.queue = deque()
        self.ready = Condition()
        self.closed = False
        self.failure = None
        self.thread = Thread(target=self._run, daemon=True, name="CTC")
        self.thread.start()

    def submit(self, window: Window, at: float):
        with self.ready:
            if self.failure:
                raise self.failure
            if self.queue and not self.queue[-1][0].final:
                self.queue.pop()
            if len(self.queue) >= 8:
                raise RuntimeError("Decoder fell behind. Close other CPU-heavy apps and retry.")
            self.queue.append((window, at, perf_counter()))
            self.ready.notify()

    def _run(self):
        try:
            while True:
                with self.ready:
                    self.ready.wait_for(lambda: self.queue or self.closed)
                    if not self.queue:
                        return
                    window, at, submitted = self.queue.popleft()
                prediction = window.recognize(self.reader, self.english)
                self.emit(Caption(prediction, window.final, perf_counter() - submitted, at))
        except Exception as exc:  # noqa: BLE001 - re-raised on the capture thread
            self.failure = exc

    def close(self):
        with self.ready:
            self.closed = True
            self.ready.notify()
        self.thread.join()
        if self.failure:
            raise self.failure
