"""Private JSON-lines pipe between the Windows shell and the warm visual decoder."""

import base64
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import cv2

from .assets import ROOT
from .dictation import Paragraph, correct_test, local_profile
from .language import English
from .live import listen
from .model import Reader
from .target import Target, UnsafeTarget
from .terms import Terms
from .vision import Tracker

REPLAY = ROOT / "test.mp4"
lock = threading.Lock()


def emit(kind, **data):
    with lock:
        print(json.dumps({"type": kind, **data}, separators=(",", ":")), flush=True)


class Writer:
    def __init__(self):
        self.target = None

    def bind(self, hwnd):
        import comtypes

        comtypes.CoInitialize()
        try:
            self.target = Target(hwnd)
            emit("bound")
        except Exception as exc:  # noqa: BLE001 - fail closed on COM/provider exceptions
            self.disable(exc)

    def disable(self, error):
        self.target = None
        message = str(error) if isinstance(error, UnsafeTarget) else "Can't verify this text field."
        emit("warning", message=message + " Your transcript stays in the app.")

    def update(self, text):
        if self.target:
            try:
                self.target.update(text)
            except Exception as exc:  # noqa: BLE001 - never retarget after a write failure
                self.disable(exc)

    def close(self):
        import comtypes

        self.target = None
        comtypes.CoUninitialize()


class Session:
    def __init__(self, reader, english, request):
        self.reader, self.english = reader, english
        terms = Terms(request.get("vocabulary", []))
        english.set_terms(terms)
        self.text = Paragraph(local_profile(request["whisper"]), terms)
        self.can_learn = False
        self.stop = threading.Event()
        self.request = request
        self.thread = threading.Thread(target=self.run, name="capture")
        self.next_frame = 0
        self.writer = Writer() if request["mode"] == "live" else None

    def preview(self, frame, mouth, active, fps):
        now = perf_counter()
        if now < self.next_frame:
            return
        if not self.next_frame:
            emit("tracking")
        self.next_frame = now + 0.065
        height, width = frame.shape[:2]
        target = cv2.resize(frame, (768, round(768 * height / width)))
        ok, jpg = cv2.imencode(".jpg", target, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if ok:
            center = [mouth.center[0] / width, mouth.center[1] / height] if mouth else None
            emit(
                "preview",
                jpg=base64.b64encode(jpg).decode("ascii"),
                center=center,
                active=active,
                fps=round(fps),
            )

    def caption(self, event):
        text = self.text.revise(event)
        emit("caption", text=text, final=event.final, ms=round(event.elapsed * 1000))
        if self.writer:
            self.writes.submit(self.writer.update, text)

    def run(self):
        req = self.request
        try:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="caret") as self.writes:
                if self.writer:
                    self.writes.submit(self.writer.bind, req["hwnd"]).result()
                try:
                    if not self.stop.is_set():
                        listen(
                            self.reader,
                            self.english,
                            self.caption,
                            self.stop,
                            camera=req["camera"],
                            video=REPLAY if req["mode"] == "replay" else None,
                            preview=self.preview,
                            whisper=lambda: req["whisper"],
                        )
                finally:
                    if self.writer:
                        self.writes.submit(self.writer.close).result()
            self.can_learn = req["mode"] == "test" and len(self.text.raw) == 1
        except Exception as exc:  # noqa: BLE001 - report camera/decoder errors across IPC
            emit("error", message=str(exc))
        finally:
            emit("done", text=self.text.committed, canLearn=self.can_learn)

    def correct(self, text):
        if not self.can_learn:
            return
        try:
            if correct_test(self.request["mode"], self.request["whisper"], self.text, text):
                self.can_learn = False
                emit("learned")
            else:
                emit("error", message="Keep at least two matching words close to the correction.")
        except OSError:
            emit("error", message="Couldn't save the local correction.")


def main():
    if sys.platform == "win32":
        import comtypes.client

        comtypes.client.GetModule("UIAutomationCore.dll")
    cv2.setNumThreads(1)
    reader, english = Reader(), English()
    # Load the landmark runtime once before the first shortcut, with the camera off.
    Tracker().close()
    emit("ready", replay=REPLAY.is_file())
    current = None
    try:
        for line in sys.stdin:
            request = json.loads(line)
            if request["action"] == "stop":
                if current:
                    current.stop.set()
            elif request["action"] == "correct" and current:
                current.correct(request["text"])
            elif request["action"] == "start" and request["mode"] in {"test", "live", "replay"}:
                if current:
                    current.stop.set()
                    current.thread.join()
                current = Session(reader, english, request)
                current.thread.start()
    finally:
        if current:
            current.stop.set()
            current.thread.join()


if __name__ == "__main__":
    main()
