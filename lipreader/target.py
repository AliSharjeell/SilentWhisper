"""Revise only this session's text at a verified Windows edit caret."""

import ctypes as ct
import time
from ctypes import wintypes as win
from dataclasses import dataclass


class UnsafeTarget(Exception):
    """Stop writing and keep the transcript in the app."""


@dataclass(frozen=True)
class Caret:
    left: str
    right: str

    def after(self, text):
        return Caret((self.left + text)[-64:], self.right)


def difference(old: str, new: str):
    common = 0
    for a, b in zip(old, new):
        if a != b:
            break
        common += 1
    return old[common:], new[common:]


class Keyboard(ct.Structure):
    _fields_ = [
        ("key", win.WORD),
        ("char", win.WORD),
        ("flags", win.DWORD),
        ("time", win.DWORD),
        ("info", ct.c_size_t),
    ]


class Payload(ct.Union):
    _fields_ = [
        ("key", Keyboard),
        ("mouse", ct.c_byte * (32 if ct.sizeof(ct.c_void_p) == 8 else 24)),
    ]


class Input(ct.Structure):
    _fields_ = [("kind", win.DWORD), ("data", Payload)]


def _dispatch(user, events):
    if not events:
        return
    batch = (Input * len(events))(*events)
    if user.SendInput(len(events), batch, ct.sizeof(Input)) != len(events):
        raise UnsafeTarget("Windows blocked typing in this app.")


def _backspace_events(count: int):
    # VK_BACK is used only on a range we verified immediately before deleting. No clipboard or Enter.
    return [Input(1, Payload(key=Keyboard(8, 0, up))) for _ in range(count) for up in (0, 2)]


def _text_events(text: str):
    events = []
    for char in text:
        code = ord(char)
        if not 32 <= code < 127:
            raise UnsafeTarget("Only plain English text can be typed.")
        for up in (0, 2):
            events.append(Input(1, Payload(key=Keyboard(0, code, 4 | up))))
    return events


def backspace(user, count: int):
    _dispatch(user, _backspace_events(count))


def send(user, text):
    if text:
        _dispatch(user, _text_events(text))


def _normalize(text: str) -> str:
    return text.replace("\u00a0", " ").replace("\u2019", "'")


class Target:
    """Create, update and release this object on one COM apartment thread."""

    def __init__(self, hwnd: int):
        import comtypes.client

        self.user = ct.windll.user32
        self.user.GetForegroundWindow.restype = win.HWND
        self.hwnd = hwnd
        self.ui = comtypes.client.GetModule("UIAutomationCore.dll")
        self.client = comtypes.client.CreateObject(
            self.ui.CUIAutomation, interface=self.ui.IUIAutomation
        )
        allowed = (
            self.ui.UIA_EditControlTypeId,
            self.ui.UIA_DocumentControlTypeId,
            self.ui.UIA_GroupControlTypeId,
            self.ui.UIA_CustomControlTypeId,
        )
        # Browsers enable UIA lazily on the first query, briefly returning the outer pane.
        for attempt in range(8):
            if self.user.GetForegroundWindow() != self.hwnd:
                raise UnsafeTarget("Typing stopped when the active window changed.")
            self.element = self.client.GetFocusedElement()
            handle = self.element.CurrentNativeWindowHandle
            name = ct.create_unicode_buffer(64)
            self.user.GetClassNameW(handle, name, len(name))
            self.edit = handle if name.value.lower() == "edit" else None
            if self.edit or (
                self.element.CurrentControlType in allowed
                and self.element.GetCurrentPattern(self.ui.UIA_TextPatternId)
            ):
                break
            if attempt < 7:
                time.sleep(0.05)
        self._check()
        if not self.edit and self.element.CurrentControlType not in allowed:
            raise UnsafeTarget("Focus an editable text field before starting.")
        self.origin = self._caret()[0]
        self.initial_origin = self.origin
        self.written = ""

    def _check(self):
        if self.user.GetForegroundWindow() != self.hwnd:
            raise UnsafeTarget("Typing stopped when the active window changed.")
        focused = self.client.GetFocusedElement()
        if not self.client.CompareElements(self.element, focused):
            raise UnsafeTarget("Typing stopped when the focused field changed.")
        if focused.CurrentIsPassword or not focused.CurrentIsEnabled:
            raise UnsafeTarget("This field is protected.")

    def _caret(self):
        self._check()
        if self.edit:
            if self.user.GetWindowLongW(self.edit, -16) & (0x20 | 0x800):
                raise UnsafeTarget("This field is protected or read-only.")
            start, end = win.DWORD(), win.DWORD()
            self._message(0xB0, ct.byref(start), ct.byref(end))  # EM_GETSEL
            if start.value != end.value:
                raise UnsafeTarget("Clear the selection before dictating.")
            size = self._message(0x0E) + 1
            if size > 1_000_000:
                raise UnsafeTarget("This field is too large to track.")
            buf = ct.create_unicode_buffer(size)
            self._message(0x0D, size, buf)
            pos = start.value
            return Caret(buf[max(0, pos - 64) : pos], buf[pos : pos + 64].split("\0")[0]), pos
        raw_pattern = self.element.GetCurrentPattern(self.ui.UIA_TextPatternId)
        if not raw_pattern:
            raise UnsafeTarget("Focus an editable text field before starting.")
        pattern = raw_pattern.QueryInterface(self.ui.IUIAutomationTextPattern)
        selection = pattern.GetSelection()
        if selection.Length != 1:
            raise UnsafeTarget("Place a single caret in an editable field.")
        caret = selection.GetElement(0)
        if caret.CompareEndpoints(0, caret, 1) != 0:
            raise UnsafeTarget("Clear the selection before dictating.")
        if caret.GetAttributeValue(self.ui.UIA_IsReadOnlyAttributeId) == True:
            raise UnsafeTarget("This field is read-only.")
        value = self.element.GetCurrentPattern(self.ui.UIA_ValuePatternId)
        if value:
            field = value.QueryInterface(self.ui.IUIAutomationValuePattern)
            if field.CurrentIsReadOnly:
                raise UnsafeTarget("This field is read-only.")
            # Empty web inputs can expose the accessibility label as a range.
            if (
                self.element.CurrentControlType == self.ui.UIA_EditControlTypeId
                and not field.CurrentValue
            ):
                return Caret("", ""), caret
        left, right = caret.Clone(), caret.Clone()
        left.MoveEndpointByUnit(0, 0, -64)
        right.MoveEndpointByUnit(1, 0, 64)
        # Chromium can move outside the focused textarea into other page content.
        document = pattern.DocumentRange
        if left.CompareEndpoints(0, document, 0) < 0:
            left.MoveEndpointByRange(0, document, 0)
        if right.CompareEndpoints(1, document, 1) > 0:
            right.MoveEndpointByRange(1, document, 1)
        left_text = _normalize(left.GetText(-1))[-64:]
        right_text = _normalize(right.GetText(-1))[:64]
        if not right_text.strip("\r\n"):
            right_text = ""
        return Caret(left_text, right_text), caret

    def _message(self, msg, wparam=0, lparam=0):
        result = ct.c_size_t()
        if not self.user.SendMessageTimeoutW(
            self.edit, msg, wparam, lparam, 2, 250, ct.byref(result)
        ):
            raise UnsafeTarget("The editor stopped responding.")
        return result.value

    def update(self, text: str):
        text = " ".join(text.split())
        if text == self.written:
            return
        # A stop shortcut can still be down when the last window is decoded.
        for _ in range(80):
            if not any(self.user.GetAsyncKeyState(key) & 0x8000 for key in (16, 17, 18, 91, 92)):
                break
            time.sleep(0.01)
        else:
            raise UnsafeTarget("Release modifier keys to type.")
        snapshot, caret = self._caret()
        if snapshot != self.origin.after(self.written):
            raise UnsafeTarget("Typing stopped because the text or caret changed.")
        was_empty = not self.written
        remove, insert = difference(self.written, text)
        if self.edit:
            self._check()
            if remove:
                self._message(0xB1, caret - len(remove), caret)  # EM_SETSEL
            self._message(0xC2, 1, ct.c_wchar_p(insert))  # EM_REPLACESEL
        elif remove:
            caret.MoveEndpointByUnit(0, 0, -len(remove))
            if _normalize(caret.GetText(-1)) != remove:
                raise UnsafeTarget("Could not verify the previous draft.")
        if not self.edit:
            events = (_backspace_events(len(remove)) if remove else []) + _text_events(insert)
            self._check()
            _dispatch(self.user, events)
        self.written = text
        # Don't assume an editor accepted synthetic input. A mismatch is terminal.
        for _ in range(30):
            time.sleep(0.02)
            try:
                observed, _ = self._caret()
                if observed == self.origin.after(text):
                    return
                # Rich-text fields (e.g. ProseMirror) drop CSS/DOM placeholder text on first input.
                if (
                    was_empty
                    and self.origin != Caret("", "")
                    and observed == Caret("", "").after(text)
                ):
                    self.origin = Caret("", "")
                    return
                if not text and observed == self.initial_origin:
                    self.origin = self.initial_origin
                    return
            except UnsafeTarget:
                self._check()
        raise UnsafeTarget("This editor changed the draft. Copy the transcript from the app.")
