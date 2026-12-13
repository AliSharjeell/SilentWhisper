"""Opt-in integration test only types into a disposable Windows edit window."""

import ctypes as ct
import os
import sys
import threading
from ctypes import wintypes as win

import pytest

from lipreader.target import Caret, Target, UnsafeTarget, _normalize, difference


def test_revision_preserves_existing_prefix_and_right_context():
    assert difference("I can love you", "I love you") == ("can love you", "love you")
    assert difference("Go", "Go now") == ("", " now")
    assert difference("Done", "Done") == ("", "")
    assert Caret("a" * 64, "Z").after("Abc") == Caret("a" * 61 + "Abc", "Z")
    assert _normalize("What\u2019s\u00a0up") == "What's up"


@pytest.mark.skipif(
    sys.platform != "win32" or not os.getenv("WCT_EDIT_TEST"),
    reason="Requires an interactive Windows desktop",
)
def test_revise_real_edit():
    user = ct.windll.user32
    user.CreateWindowExW.restype = win.HWND
    user.GetForegroundWindow.restype = win.HWND
    opened = threading.Event()
    handles = []

    def field():
        hwnd = user.CreateWindowExW(
            0, "Edit", "Left  Right", 0x10CF0080, 50, 50, 420, 90, None, None, None, None
        )
        handles.append(hwnd)
        user.SetForegroundWindow(hwnd)
        user.SetFocus(hwnd)
        user.SendMessageW(hwnd, 0xB1, 5, 5)
        opened.set()
        msg = win.MSG()
        while user.GetMessageW(ct.byref(msg), None, 0, 0) > 0:
            user.TranslateMessage(ct.byref(msg))
            user.DispatchMessageW(ct.byref(msg))
            if not user.IsWindow(hwnd):
                break

    thread = threading.Thread(target=field, daemon=True)
    thread.start()
    assert opened.wait(4)
    hwnd = handles[0]
    try:
        assert hwnd and user.GetForegroundWindow() == hwnd
        target = Target(hwnd)
        buffer = ct.create_unicode_buffer(1024)
        for value in ("We", "We are", "We will come", "We will", "We will", "We will be there"):
            target.update(value)
            user.GetWindowTextW(hwnd, buffer, len(buffer))
            assert buffer.value == f"Left {value} Right"
        user.SendMessageW(hwnd, 0xB1, 1, 1)
        with pytest.raises(UnsafeTarget):
            target.update("New")
        user.GetWindowTextW(hwnd, buffer, len(buffer))
        assert buffer.value == "Left We will be there Right"
    finally:
        user.PostMessageW(hwnd, 0x10, 0, 0)
        thread.join(timeout=1)
