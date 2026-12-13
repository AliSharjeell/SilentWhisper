"""Video-only laptop capture and paced file replay for the same live pipeline."""

import sys
from pathlib import Path
from threading import Event, Lock
from time import perf_counter

import cv2

from .video import frames


def webcam(index: int, stop: Event):
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        device = cv2.VideoCapture(index, backend)
        try:
            if not device.isOpened():
                continue
            device.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            device.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            device.set(cv2.CAP_PROP_FPS, 30)
            # DirectShow can revert to 10 fps YUY2 on resolution changes.
            # Negotiate MJPEG last so 720p stays at the requested 30 fps.
            device.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            first = None
            while not stop.is_set():
                ok, frame = device.read()
                if not ok:
                    if first is None:
                        break
                    raise RuntimeError("Camera disconnected. Reconnect it and press Start.")
                now = perf_counter()
                if first is None:
                    first = now
                yield now - first, frame
            if stop.is_set():
                return
        finally:
            device.release()
    raise RuntimeError("Camera unavailable. Check camera access or close other camera apps.")


class WarmCamera:
    """Keep an open webcam handle between sessions so shortcuts start immediately."""

    def __init__(self):
        self._lock = Lock()
        self.index: int | None = None
        self._device: cv2.VideoCapture | None = None

    def _open(self, index: int) -> cv2.VideoCapture:
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_ANY]
        for backend in backends:
            device = cv2.VideoCapture(index, backend)
            if not device.isOpened():
                device.release()
                continue
            device.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            device.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            device.set(cv2.CAP_PROP_FPS, 30)
            # DirectShow can revert to 10 fps YUY2 on resolution changes.
            # Negotiate MJPEG last so 720p stays at the requested 30 fps.
            device.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            return device
        raise RuntimeError("Camera unavailable. Check camera access or close other camera apps.")

    def _acquire(self, index: int) -> tuple[cv2.VideoCapture, bool]:
        with self._lock:
            if self._device is not None and self._device.isOpened() and self.index == index:
                return self._device, True
            if self._device is not None:
                self._device.release()
                self._device = None
                self.index = None
            device = self._open(index)
            self._device = device
            self.index = index
            return device, False

    def close(self):
        with self._lock:
            if self._device is not None:
                self._device.release()
                self._device = None
                self.index = None

    def stream(self, index: int, stop: Event, keep_open: bool = True):
        device, reused = self._acquire(index)
        try:
            first = None
            if reused:
                # Flush stale frames buffered while idle; stop once grab waits for a live frame.
                for _ in range(5):
                    if stop.is_set():
                        return
                    t0 = perf_counter()
                    if not device.grab():
                        self.close()
                        device, reused = self._acquire(index)
                        break
                    if perf_counter() - t0 > 0.012:
                        ok, frame = device.retrieve()
                        if ok:
                            first = perf_counter()
                            yield 0.0, frame
                        break
            while not stop.is_set():
                ok, frame = device.read()
                if not ok:
                    if first is None and reused:
                        self.close()
                        device, reused = self._acquire(index)
                        continue
                    self.close()
                    if first is None:
                        raise RuntimeError(
                            "Camera unavailable. Check camera access or close other camera apps."
                        )
                    raise RuntimeError("Camera disconnected. Reconnect it and press Start.")
                now = perf_counter()
                if first is None:
                    first = now
                yield now - first, frame
        finally:
            if not keep_open:
                self.close()


def replay(path: Path, stop: Event):
    start = None
    for time, frame in frames(path):
        if start is None:
            start = perf_counter() - time
        if stop.wait(max(0, time + start - perf_counter())):
            return
        yield time, frame
