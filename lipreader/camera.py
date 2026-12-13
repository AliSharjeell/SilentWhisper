"""Video-only laptop capture and paced file replay for the same live pipeline."""

import sys
from pathlib import Path
from threading import Event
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


def replay(path: Path, stop: Event):
    start = None
    for time, frame in frames(path):
        if start is None:
            start = perf_counter() - time
        if stop.wait(max(0, time + start - perf_counter())):
            return
        yield time, frame
