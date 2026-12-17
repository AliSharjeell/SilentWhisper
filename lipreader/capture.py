"""Screen, window and video-file frame sources for the Video tab."""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from pathlib import Path
from threading import Event
from time import perf_counter

import cv2
import numpy as np
from PIL import ImageGrab

from .model import FPS

MAX_WIDTH = 1280
TARGET_FPS = 30.0
PW_RENDERFULLCONTENT = 2


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", wintypes.WCHAR * 32),
    ]


class _DISPLAY_DEVICEW(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("DeviceName", wintypes.WCHAR * 32),
        ("DeviceString", wintypes.WCHAR * 128),
        ("StateFlags", wintypes.DWORD),
        ("DeviceID", wintypes.WCHAR * 128),
        ("DeviceKey", wintypes.WCHAR * 128),
    ]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


def _dpi_aware() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:  # noqa: BLE001 - older Windows builds
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:  # noqa: BLE001
            pass


def _monitors() -> list[dict]:
    if sys.platform != "win32":
        return [{"id": "screen-0", "name": "Screen 1", "width": 0, "height": 0, "primary": True,
                 "bbox": None}]
    _dpi_aware()
    user32 = ctypes.windll.user32
    found: list[dict] = []
    monitor_proc = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT),
        wintypes.LPARAM,
    )

    def callback(hmonitor, _hdc, _rect, _lparam):
        info = _MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        if not user32.GetMonitorInfoW(hmonitor, ctypes.byref(info)):
            return True
        device = info.szDevice
        device_info = _DISPLAY_DEVICEW()
        device_info.cb = ctypes.sizeof(_DISPLAY_DEVICEW)
        friendly = ""
        if user32.EnumDisplayDevicesW(device, 0, ctypes.byref(device_info), 0):
            friendly = device_info.DeviceString.strip()
        rect = info.rcMonitor
        width = rect.right - rect.left
        height = rect.bottom - rect.top
        number = len(found) + 1
        name = friendly or f"Screen {number}"
        found.append({
            "id": device,
            "name": f"{name} ({width}×{height})" if width and height else name,
            "width": int(width),
            "height": int(height),
            "primary": bool(info.dwFlags & 1),
            "bbox": (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)),
        })
        return True

    user32.EnumDisplayMonitors(0, 0, monitor_proc(callback), 0)
    if not found:
        found.append({
            "id": "screen-0", "name": "Entire screen", "width": 0, "height": 0,
            "primary": True, "bbox": None,
        })
    return found


def _windows() -> list[dict]:
    if sys.platform != "win32":
        return []
    _dpi_aware()
    user32 = ctypes.windll.user32
    found: list[dict] = []
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def callback(hwnd, _lparam):
        try:
            if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if not title:
                return True
            rect = wintypes.RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return True
            if rect.right - rect.left < 48 or rect.bottom - rect.top < 48:
                return True
            found.append({"id": int(hwnd), "title": title[:120]})
        except Exception:  # noqa: BLE001 - skip windows that vanish during enumeration
            return True
        return True

    user32.EnumWindows(enum_proc(callback), 0)
    return found[:80]


def list_sources() -> dict:
    """Return selectable screens and top-level windows for the Video tab."""
    monitors = [
        {key: value for key, value in monitor.items() if key != "bbox"}
        for monitor in _monitors()
    ]
    return {"monitors": monitors, "windows": _windows()}


def _downscale(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    if width <= MAX_WIDTH:
        return frame
    scale = MAX_WIDTH / float(width)
    return cv2.resize(frame, (MAX_WIDTH, max(1, round(height * scale))), interpolation=cv2.INTER_AREA)


def _grab(bbox: tuple[int, int, int, int] | None) -> np.ndarray:
    image = ImageGrab.grab(bbox=bbox, all_screens=True)
    rgb = np.asarray(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    rect = wintypes.RECT()
    if not ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    if rect.right - rect.left < 8 or rect.bottom - rect.top < 8:
        return None
    return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)


def _print_window(hwnd: int, width: int, height: int) -> np.ndarray | None:
    if sys.platform != "win32":
        return None
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    hdc = user32.GetWindowDC(hwnd)
    if not hdc:
        return None
    mem = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, width, height)
    old = gdi32.SelectObject(mem, bmp)
    try:
        if not user32.PrintWindow(hwnd, mem, PW_RENDERFULLCONTENT):
            return None
        header = _BITMAPINFOHEADER()
        header.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        header.biWidth = width
        header.biHeight = -height
        header.biPlanes = 1
        header.biBitCount = 32
        header.biCompression = 0
        buffer = ctypes.create_string_buffer(width * height * 4)
        if not gdi32.GetDIBits(mem, bmp, 0, height, buffer, ctypes.byref(header), 0):
            return None
        pixels = np.frombuffer(buffer, dtype=np.uint8).reshape(height, width, 4)
        frame = pixels[:, :, :3].copy()
        if frame.size == 0 or frame.max() == 0:
            return None
        return frame
    finally:
        gdi32.SelectObject(mem, old)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem)
        user32.ReleaseDC(hwnd, hdc)


def monitor_frames(monitor_id: str, stop: Event):
    """Yield timestamped screen captures for one monitor at about 30 fps."""
    _dpi_aware()
    match = next((item for item in _monitors() if item["id"] == monitor_id), None)
    if match is None:
        match = next((item for item in _monitors() if item["primary"]), None)
    if match is None:
        raise ValueError("That screen is no longer available.")
    bbox = match["bbox"]
    first = None
    while not stop.is_set():
        stamp = perf_counter()
        try:
            frame = _downscale(_grab(bbox))
        except Exception as exc:  # noqa: BLE001 - surface capture errors to the app
            raise RuntimeError(f"Screen capture failed: {exc}") from exc
        if first is None:
            first = stamp
        yield stamp - first, frame
        delay = 1.0 / TARGET_FPS - (perf_counter() - stamp)
        if delay > 0 and stop.wait(delay):
            return


def window_frames(window_id: int, stop: Event):
    """Yield timestamped captures of one top-level window at about 30 fps."""
    _dpi_aware()
    user32 = ctypes.windll.user32
    hwnd = int(window_id)
    first = None
    while not stop.is_set():
        if not user32.IsWindow(hwnd):
            return
        rect = _window_rect(hwnd)
        if rect is None:
            if stop.wait(0.05):
                return
            continue
        width, height = rect[2] - rect[0], rect[3] - rect[1]
        stamp = perf_counter()
        frame = _print_window(hwnd, width, height)
        if frame is None:
            try:
                frame = _grab(rect)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"Window capture failed: {exc}") from exc
        frame = _downscale(frame)
        if first is None:
            first = stamp
        yield stamp - first, frame
        delay = 1.0 / TARGET_FPS - (perf_counter() - stamp)
        if delay > 0 and stop.wait(delay):
            return


def video_frames(path: Path, stop: Event, start_time: float = 0.0):
    """Replay a video file in real time, optionally starting at a seek position."""
    camera = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not camera.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    rate = camera.get(cv2.CAP_PROP_FPS) or FPS
    offset = max(0.0, float(start_time or 0.0))
    if offset > 0:
        camera.set(cv2.CAP_PROP_POS_MSEC, offset * 1000.0)
    origin = perf_counter() - offset
    previous = offset - 1.0 / rate
    try:
        while not stop.is_set():
            ok, frame = camera.read()
            if not ok:
                return
            stamp = camera.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if stamp <= previous:
                stamp = previous + 1.0 / rate
            previous = stamp
            delay = stamp + origin - perf_counter()
            if delay > 0 and stop.wait(delay):
                return
            yield stamp, frame
    finally:
        camera.release()
