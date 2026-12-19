from threading import Event

import numpy as np
import pytest

from lipreader import capture


def test_missing_display_cannot_fall_back_to_primary(monkeypatch):
    monkeypatch.setattr(capture.sys, "platform", "win32")
    monkeypatch.setattr(capture, "_dpi_aware", lambda: None)
    monkeypatch.setattr(capture, "_monitors", lambda: [{"id": "primary", "primary": True}])
    monkeypatch.setattr(capture, "_dxcam_for_monitor", lambda _: pytest.fail("unselected display"))
    with pytest.raises(ValueError, match="no longer available"):
        next(capture.monitor_frames("disconnected", Event()))


def test_file_capture_seeks_and_closes(monkeypatch, tmp_path):
    class Source:
        released = False

        def isOpened(self):
            return True

        def set(self, k, v):
            self.offset = v

        def get(self, k):
            return 25 if k == capture.cv2.CAP_PROP_FPS else self.offset

        def read(self):
            return True, np.zeros((20, 20, 3), dtype=np.uint8)

        def release(self):
            self.released = True

    source = Source()
    monkeypatch.setattr(capture.cv2, "VideoCapture", lambda *_: source)
    stop = Event()
    frames = capture.video_frames(tmp_path / "video.mp4", stop, 1.5)
    assert next(frames)[0] == 1.5
    stop.set()
    assert list(frames) == [] and source.released
