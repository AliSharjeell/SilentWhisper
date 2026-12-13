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
    # VK_BACK only deletes characters we sent in this session. No clipboard or Enter.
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
    # Send in small chunks so JS/ProseMirror rich-text editors don't drop rapid deletes.
    remaining = count
    while remaining > 0:
        chunk = min(remaining, 16)
        _dispatch(user, _backspace_events(chunk))
        remaining -= chunk
        if remaining > 0:
            time.sleep(0.008)


def send(user, text):
    if not text:
        return
    # Chunk long strings so web composers process every synthetic keystroke in order.
    for start in range(0, len(text), 24):
        _dispatch(user, _text_events(text[start : start + 24]))
        if start + 24 < len(text):
            time.sleep(0.006)


def _normalize(text: str) -> str:
    return text.replace("\u00a0", " ").replace("\u2019", "'")


def _rect_overlaps(a, b, pad: int = 24) -> bool:
    if not a or not b:
        return False
    return not (
        a.right + pad < b.left
        or b.right + pad < a.left
        or a.bottom + pad < b.top
        or b.bottom + pad < a.top
    )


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
        self._allowed = (
            self.ui.UIA_EditControlTypeId,
            self.ui.UIA_DocumentControlTypeId,
            self.ui.UIA_GroupControlTypeId,
            self.ui.UIA_CustomControlTypeId,
        )
        # Browsers enable UIA lazily on the first query, briefly returning the outer pane.
        self.element = None
        self.edit = None
        for attempt in range(8):
            if self.user.GetForegroundWindow() != self.hwnd:
                raise UnsafeTarget("Typing stopped when the active window changed.")
            try:
                self.element = self.client.GetFocusedElement()
            except Exception:  # noqa: BLE001
                self.element = None
            if self.element is not None:
                handle = self.element.CurrentNativeWindowHandle
                name = ct.create_unicode_buffer(64)
                self.user.GetClassNameW(handle, name, len(name))
                self.edit = handle if name.value.lower() == "edit" else None
                if self.edit or (
                    self.element.CurrentControlType in self._allowed
                    and self.element.GetCurrentPattern(self.ui.UIA_TextPatternId)
                ):
                    break
            if attempt < 7:
                time.sleep(0.05)
        if self.element is None:
            raise UnsafeTarget("Focus an editable text field before starting.")
        self._anchor_id = self._safe_attr(self.element, "CurrentAutomationId", "")
        self._anchor_rect = self._safe_attr(self.element, "CurrentBoundingRectangle", None)
        self._check()
        if not self.edit and self.element.CurrentControlType not in self._allowed:
            raise UnsafeTarget("Focus an editable text field before starting.")
        if self.edit:
            self.origin = self._caret()[0]
        else:
            self._verify_uia_editable()
            self.origin = Caret("", "")
        self.written = ""

    @staticmethod
    def _safe_attr(obj, attr: str, default):
        try:
            return getattr(obj, attr)
        except Exception:  # noqa: BLE001
            return default

    def _same_composer(self, focused) -> bool:
        ctype = self._safe_attr(focused, "CurrentControlType", 0)
        if ctype not in (*self._allowed, self.ui.UIA_TextControlTypeId):
            return False
        if (
            self._anchor_id
            and self._safe_attr(focused, "CurrentAutomationId", "") == self._anchor_id
        ):
            return True
        rect = self._safe_attr(focused, "CurrentBoundingRectangle", None)
        return _rect_overlaps(self._anchor_rect, rect)

    def _check(self):
        if self.user.GetForegroundWindow() != self.hwnd:
            raise UnsafeTarget("Typing stopped when the active window changed.")
        focused = None
        for attempt in range(3):
            try:
                focused = self.client.GetFocusedElement()
                break
            except Exception:  # noqa: BLE001
                if attempt < 2:
                    time.sleep(0.02)
        if focused is None:
            return
        if self._safe_attr(focused, "CurrentIsPassword", False) or not self._safe_attr(
            focused, "CurrentIsEnabled", True
        ):
            raise UnsafeTarget("This field is protected.")
        same = False
        try:
            same = bool(self.client.CompareElements(self.element, focused))
        except Exception:  # noqa: BLE001
            same = False
        if not same:
            if not self.edit and self._same_composer(focused):
                # Rich-text composers (e.g. ProseMirror/React) can replace internal AX nodes on edit.
                self.element = focused
                rect = self._safe_attr(focused, "CurrentBoundingRectangle", None)
                if rect:
                    self._anchor_rect = rect
                return
            raise UnsafeTarget("Typing stopped when the focused field changed.")

    def _verify_uia_editable(self):
        value = self.element.GetCurrentPattern(self.ui.UIA_ValuePatternId)
        if value:
            field = value.QueryInterface(self.ui.IUIAutomationValuePattern)
            if field.CurrentIsReadOnly:
                raise UnsafeTarget("This field is read-only.")
        raw_pattern = self.element.GetCurrentPattern(self.ui.UIA_TextPatternId)
        if not raw_pattern:
            if self.element.CurrentControlType not in (
                self.ui.UIA_EditControlTypeId,
                self.ui.UIA_DocumentControlTypeId,
            ):
                raise UnsafeTarget("Focus an editable text field before starting.")
            return
        pattern = raw_pattern.QueryInterface(self.ui.IUIAutomationTextPattern)
        selection = pattern.GetSelection()
        if selection.Length == 1:
            caret = selection.GetElement(0)
            if caret.CompareEndpoints(0, caret, 1) != 0:
                raise UnsafeTarget("Clear the selection before dictating.")
            if caret.GetAttributeValue(self.ui.UIA_IsReadOnlyAttributeId) == True:
                raise UnsafeTarget("This field is read-only.")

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
        remove, insert = difference(self.written, text)
        if self.edit:
            snapshot, caret = self._caret()
            if snapshot != self.origin.after(self.written):
                raise UnsafeTarget("Typing stopped because the text or caret changed.")
            self._check()
            if remove:
                self._message(0xB1, caret - len(remove), caret)  # EM_SETSEL
            self._message(0xC2, 1, ct.c_wchar_p(insert))  # EM_REPLACESEL
            self.written = text
            for _ in range(12):
                time.sleep(0.015)
                try:
                    observed, _ = self._caret()
                    if observed == self.origin.after(text):
                        return
                except UnsafeTarget:
                    self._check()
            raise UnsafeTarget("This editor changed the draft. Copy the transcript from the app.")
        # Modern browser / rich-text editors (ProseMirror, Slate, Monaco, etc.) mutate DOM/UIA
        # asynchronously, wrap lines, strip placeholders, and inject zero-width spaces.
        # Verify window + focus safety, then apply the exact delta via chunked SendInput.
        self._check()
        if remove:
            backspace(self.user, len(remove))
            if insert:
                time.sleep(0.015)
        if insert:
            self._check()
            send(self.user, insert)
        self.written = text
