"""Screen, window and video-file frame sources for the Video tab."""

from __future__ import annotations

import ctypes
import logging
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
MAX_HEIGHT = 720
TARGET_FPS = 30.0
log = logging.getLogger(__name__)
PW_RENDERFULLCONTENT = 2

if sys.platform == "win32":
    try:
        import dxcam
    except Exception:  # noqa: BLE001 - keep the GDI fallback when DXcam is unavailable
        dxcam = None
else:
    dxcam = None

if sys.platform == "win32":
    _user32 = ctypes.windll.user32
    _gdi32 = ctypes.windll.gdi32
    _user32.GetDC.restype = wintypes.HDC
    _user32.GetDC.argtypes = [wintypes.HWND]
    _user32.GetWindowDC.restype = wintypes.HDC
    _user32.GetWindowDC.argtypes = [wintypes.HWND]
    _user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    _user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    _user32.PrintWindow.restype = wintypes.BOOL
    _user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.GetWindowRect.restype = wintypes.BOOL
    _user32.IsWindow.argtypes = [wintypes.HWND]
    _user32.IsWindow.restype = wintypes.BOOL
    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.IsWindowVisible.restype = wintypes.BOOL
    _user32.IsIconic.argtypes = [wintypes.HWND]
    _user32.IsIconic.restype = wintypes.BOOL
    _user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    _user32.GetWindowTextLengthW.restype = ctypes.c_int
    _user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.GetWindowTextW.restype = ctypes.c_int
    _user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.GetWindowLongW.restype = wintypes.LONG
    _user32.WindowFromPoint.argtypes = [wintypes.POINT]
    _user32.WindowFromPoint.restype = wintypes.HWND
    _user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    _user32.GetAncestor.restype = wintypes.HWND
    _gdi32.CreateCompatibleDC.restype = wintypes.HDC
    _gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    _gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    _gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    _gdi32.SelectObject.restype = wintypes.HGDIOBJ
    _gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    _gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    _gdi32.DeleteDC.argtypes = [wintypes.HDC]
    _gdi32.GetDIBits.argtypes = [
        wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
        ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT,
    ]
    _gdi32.GetDIBits.restype = ctypes.c_int
    _gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    _gdi32.CreateDIBSection.argtypes = [
        wintypes.HDC, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p),
        wintypes.HANDLE, wintypes.DWORD,
    ]
    _dwmapi = ctypes.windll.dwmapi
    _dwmapi.DwmGetWindowAttribute.argtypes = [
        wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
    ]
    _dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long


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
            return


def _monitors() -> list[dict]:
    if sys.platform != "win32":
        return [{"id": "screen-0", "name": "Screen 1", "width": 0, "height": 0, "primary": True,
                 "bbox": None}]
    _dpi_aware()
    found: list[dict] = []
    monitor_proc = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT),
        wintypes.LPARAM,
    )

    def callback(hmonitor, _hdc, _rect, _lparam):
        info = _MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        if not _user32.GetMonitorInfoW(hmonitor, ctypes.byref(info)):
            return True
        device = info.szDevice
        device_info = _DISPLAY_DEVICEW()
        device_info.cb = ctypes.sizeof(_DISPLAY_DEVICEW)
        friendly = ""
        if _user32.EnumDisplayDevicesW(device, 0, ctypes.byref(device_info), 0):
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

    _user32.EnumDisplayMonitors(0, 0, monitor_proc(callback), 0)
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
    found: list[dict] = []
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def callback(hwnd, _lparam):
        try:
            if not _user32.IsWindowVisible(hwnd) or _user32.IsIconic(hwnd):
                return True
            if _user32.GetWindowLongW(hwnd, -20) & 0x80:  # WS_EX_TOOLWINDOW
                return True
            cloaked = wintypes.DWORD(0)
            if _dwmapi.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(cloaked), 4) == 0 and cloaked.value:
                return True
            length = _user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            _user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if not title:
                return True
            rect = wintypes.RECT()
            if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return True
            if rect.right - rect.left < 48 or rect.bottom - rect.top < 48:
                return True
            found.append({"id": int(hwnd), "title": title[:120]})
        except Exception:  # noqa: BLE001 - skip windows that vanish during enumeration
            return True
        return True

    _user32.EnumWindows(enum_proc(callback), 0)
    return found[:80]


def list_sources() -> dict:
    """Return selectable screens and top-level windows for the Video tab."""
    monitors = [
        {key: value for key, value in monitor.items() if key != "bbox"}
        for monitor in _monitors()
    ]
    return {"monitors": monitors, "windows": _windows()}


def _dxcam_for_monitor(monitor_id: str):
    """Return a DXcam camera bound to the monitor with this Windows device name."""
    if dxcam is None or sys.platform != "win32":
        return None
    for index in range(8):
        try:
            camera = dxcam.create(output_idx=index, output_color="BGR")
        except Exception:  # noqa: BLE001
            return None
        if camera is None:
            return None
        output = getattr(camera, "_output", None)
        if getattr(output, "devicename", None) == monitor_id:
            return camera
        try:
            camera.release()
        except Exception:
            log.debug("DXcam release failed", exc_info=True)
        del camera
    return None


def _dxcam_frames(camera, stop: Event):
    """Yield timestamped frames from a DXcam camera at about 30 fps."""
    camera.start(target_fps=int(TARGET_FPS), video_mode=True)
    first = None
    try:
        while not stop.is_set():
            frame = camera.get_latest_frame(copy=False)
            if frame is None:
                if stop.wait(0.005):
                    return
                continue
            now = perf_counter()
            if first is None:
                first = now
            yield now - first, frame
    finally:
        try:
            camera.stop()
        except Exception:
            log.debug("DXcam stop failed", exc_info=True)


def _resize(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(1.0, MAX_WIDTH / float(width), MAX_HEIGHT / float(height))
    if scale >= 1.0:
        return frame
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)


def _grab(bbox: tuple[int, int, int, int] | None) -> np.ndarray:
    image = ImageGrab.grab(bbox=bbox, all_screens=True)
    rgb = np.asarray(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    rect = wintypes.RECT()
    if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    if rect.right - rect.left < 8 or rect.bottom - rect.top < 8:
        return None
    return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)


def _root_window(hwnd: int) -> int:
    root = _user32.GetAncestor(hwnd, 2)  # GA_ROOT
    return int(root) if root else int(hwnd)


def _window_visible(hwnd: int) -> bool:
    """True when sample points of the window are not covered by other windows."""
    rect = _window_rect(hwnd)
    if rect is None:
        return False
    left, top, right, bottom = rect
    points = [
        ((left + right) // 2, (top + bottom) // 2),
        (left + (right - left) // 4, top + (bottom - top) // 4),
        (right - (right - left) // 4, top + (bottom - top) // 4),
        (left + (right - left) // 4, bottom - (bottom - top) // 4),
        (right - (right - left) // 4, bottom - (bottom - top) // 4),
    ]
    target = _root_window(hwnd)
    for x, y in points:
        hit = _user32.WindowFromPoint(wintypes.POINT(x, y))
        if not hit or _root_window(int(hit)) != target:
            return False
    return True


class _PrintGrabber:
    """Reusable GDI DIB section for PrintWindow captures."""

    def __init__(self):
        self.width = 0
        self.height = 0
        self.screen = None
        self.dc = None
        self.bitmap = None
        self.buffer = None
        self.header = None

    def ensure(self, width: int, height: int) -> None:
        if (width, height) == (self.width, self.height) and self.dc:
            return
        self.close()
        self.screen = _user32.GetDC(0)
        self.dc = _gdi32.CreateCompatibleDC(self.screen)
        self.header = _BITMAPINFOHEADER()
        self.header.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        self.header.biWidth = width
        self.header.biHeight = -height
        self.header.biPlanes = 1
        self.header.biBitCount = 32
        self.header.biCompression = 0
        bits = ctypes.c_void_p()
        self.bitmap = _gdi32.CreateDIBSection(
            self.screen, ctypes.byref(self.header), 0, ctypes.byref(bits), 0, 0,
        )
        if not self.bitmap or not bits.value:
            raise RuntimeError("Could not create the window capture buffer.")
        _gdi32.SelectObject(self.dc, self.bitmap)
        raw = (ctypes.c_ubyte * (width * height * 4)).from_address(bits.value)
        self.buffer = np.ctypeslib.as_array(raw).reshape(height, width, 4)
        self.width = width
        self.height = height

    def grab(self, hwnd: int) -> np.ndarray | None:
        if not self.dc or self.buffer is None:
            return None
        if not _user32.PrintWindow(hwnd, self.dc, PW_RENDERFULLCONTENT):
            return None
        frame = self.buffer[:, :, :3]
        if not frame.any():
            return None
        return frame

    def close(self) -> None:
        if self.dc:
            _gdi32.SelectObject(self.dc, 0)
            _gdi32.DeleteDC(self.dc)
            self.dc = None
        if self.bitmap:
            _gdi32.DeleteObject(self.bitmap)
            self.bitmap = None
        if self.screen:
            _user32.ReleaseDC(0, self.screen)
            self.screen = None
        self.width = 0
        self.height = 0
        self.buffer = None
        self.header = None


def monitor_frames(monitor_id: str, stop: Event):
    """Yield timestamped screen captures for one monitor at about 30 fps."""
    _dpi_aware()
    if sys.platform == "win32":
        monitors = _monitors()
        match = next((item for item in monitors if item["id"] == monitor_id), None)
        if match is None:
            match = next((item for item in monitors if item["primary"]), None)
        if match is None:
            raise ValueError("That screen is no longer available.")
        camera = _dxcam_for_monitor(match["id"])
        if camera is not None:
            try:
                for stamp, frame in _dxcam_frames(camera, stop):
                    yield stamp, _resize(frame)
            finally:
                try:
                    camera.release()
                except Exception:
                    log.debug("DXcam release failed", exc_info=True)
            return
        bbox = match["bbox"]
        if bbox is not None:
            first = None
            while not stop.is_set():
                stamp = perf_counter()
                frame = _resize(_grab(bbox))
                if first is None:
                    first = stamp
                yield stamp - first, frame
                delay = 1.0 / TARGET_FPS - (perf_counter() - stamp)
                if delay > 0 and stop.wait(delay):
                    return
            return
        raise RuntimeError("Screen capture is unavailable.")
    bbox = None
    first = None
    while not stop.is_set():
        stamp = perf_counter()
        frame = _resize(_grab(bbox))
        if first is None:
            first = stamp
        yield stamp - first, frame
        delay = 1.0 / TARGET_FPS - (perf_counter() - stamp)
        if delay > 0 and stop.wait(delay):
            return


def _window_dxcam_frames(hwnd: int, stop: Event):
    """Capture a visible window by cropping its monitor's DXcam frames."""
    monitors = _monitors()
    cameras: dict[str, object] = {}
    first = None
    try:
        while not stop.is_set():
            if not _user32.IsWindow(hwnd):
                return
            rect = _window_rect(hwnd)
            if rect is None:
                if stop.wait(0.02):
                    return
                continue
            cx = (rect[0] + rect[2]) // 2
            cy = (rect[1] + rect[3]) // 2
            monitor = next(
                (item for item in monitors
                 if item["bbox"] and item["bbox"][0] <= cx < item["bbox"][2]
                 and item["bbox"][1] <= cy < item["bbox"][3]),
                None,
            )
            if monitor is None or monitor["bbox"] is None:
                raise RuntimeError("The window is not on a captured screen.")
            camera = cameras.get(monitor["id"])
            if camera is None:
                camera = _dxcam_for_monitor(monitor["id"])
                if camera is None:
                    raise RuntimeError("Window capture is unavailable.")
                camera.start(target_fps=int(TARGET_FPS), video_mode=True)
                cameras[monitor["id"]] = camera
            frame = camera.get_latest_frame(copy=False)
            if frame is None:
                if stop.wait(0.005):
                    return
                continue
            mx1, my1, _, _ = monitor["bbox"]
            x1 = max(0, rect[0] - mx1)
            y1 = max(0, rect[1] - my1)
            x2 = min(frame.shape[1], rect[2] - mx1)
            y2 = min(frame.shape[0], rect[3] - my1)
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            crop = frame[y1:y2, x1:x2]
            now = perf_counter()
            if first is None:
                first = now
            yield now - first, _resize(crop)
    finally:
        for camera in cameras.values():
            try:
                camera.stop()
                camera.release()
            except Exception:
                log.debug("DXcam cleanup failed", exc_info=True)


def _window_print_frames(hwnd: int, stop: Event):
    """Capture any window with PrintWindow, including covered windows."""
    grabber = _PrintGrabber()
    first = None
    try:
        while not stop.is_set():
            if not _user32.IsWindow(hwnd):
                return
            rect = _window_rect(hwnd)
            if rect is None:
                if stop.wait(0.02):
                    return
                continue
            width, height = rect[2] - rect[0], rect[3] - rect[1]
            grabber.ensure(width, height)
            frame = grabber.grab(hwnd)
            if frame is None:
                try:
                    frame = _grab(rect)
                except Exception as exc:
                    raise RuntimeError(f"Window capture failed: {exc}") from exc
            now = perf_counter()
            if first is None:
                first = now
            yield now - first, _resize(frame)
            delay = 1.0 / TARGET_FPS - (perf_counter() - now)
            if delay > 0 and stop.wait(delay):
                return
    finally:
        grabber.close()


def window_frames(window_id: int, stop: Event):
    """Yield timestamped captures of one top-level window."""
    _dpi_aware()
    hwnd = int(window_id)
    if sys.platform == "win32":
        if _user32.IsWindow(hwnd) and _window_visible(hwnd):
            try:
                for item in _window_dxcam_frames(hwnd, stop):
                    yield item
                return
            except Exception:
                log.debug("DXcam window capture failed", exc_info=True)
        for item in _window_print_frames(hwnd, stop):
            yield item
        return
    for item in _window_print_frames(hwnd, stop):
        yield item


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
