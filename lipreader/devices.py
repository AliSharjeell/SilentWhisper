"""OS-visible camera and microphone enumeration for Windows & cross-platform fallback."""

from __future__ import annotations

import sys
from contextlib import suppress
from typing import Any, ClassVar

import cv2


def _list_dshow_cameras() -> list[dict[str, Any]]:
    """Enumerate Windows DirectShow video capture devices in exact OpenCV CAP_DSHOW order."""
    import ctypes
    from ctypes import POINTER, byref, c_int, c_ulong, c_void_p, c_wchar_p

    import comtypes
    import comtypes.automation
    from comtypes import COMMETHOD, GUID, HRESULT, IUnknown

    class IPropertyBag(IUnknown):
        _iid_ = GUID("{55272A00-42CB-11CE-8135-00AA004BB851}")
        _methods_: ClassVar[list[Any]] = [
            COMMETHOD(
                [],
                HRESULT,
                "Read",
                (["in"], c_wchar_p, "pszPropName"),
                (["in", "out"], POINTER(comtypes.automation.VARIANT), "pVar"),
                (["in"], c_void_p, "pErrorLog"),
            ),
        ]

    class IMoniker(IUnknown):
        _iid_ = GUID("{0000000f-0000-0000-C000-000000000046}")
        _methods_: ClassVar[list[Any]] = [
            COMMETHOD([], HRESULT, "GetClassID", (["out"], c_void_p, "pClassID")),
            COMMETHOD([], HRESULT, "IsDirty"),
            COMMETHOD([], HRESULT, "Load", (["in"], c_void_p, "pStm")),
            COMMETHOD([], HRESULT, "Save", (["in"], c_void_p, "pStm"), (["in"], c_int, "fClearDirty")),
            COMMETHOD([], HRESULT, "GetSizeMax", (["out"], c_void_p, "pcbSize")),
            COMMETHOD(
                [],
                HRESULT,
                "BindToObject",
                (["in"], c_void_p, "pbc"),
                (["in"], c_void_p, "pmkToLeft"),
                (["in"], POINTER(GUID), "riid"),
                (["out"], POINTER(c_void_p), "ppvObj"),
            ),
            COMMETHOD(
                [],
                HRESULT,
                "BindToStorage",
                (["in"], c_void_p, "pbc"),
                (["in"], c_void_p, "pmkToLeft"),
                (["in"], POINTER(GUID), "riid"),
                (["out"], POINTER(POINTER(IPropertyBag)), "ppvObj"),
            ),
        ]

    class IEnumMoniker(IUnknown):
        _iid_ = GUID("{00000102-0000-0000-C000-000000000046}")
        _methods_: ClassVar[list[Any]] = [
            COMMETHOD(
                [],
                HRESULT,
                "Next",
                (["in"], c_ulong, "celt"),
                (["out"], POINTER(POINTER(IMoniker)), "rgelt"),
                (["out"], POINTER(c_ulong), "pceltFetched"),
            ),
        ]

    class ICreateDevEnum(IUnknown):
        _iid_ = GUID("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
        _methods_: ClassVar[list[Any]] = [
            COMMETHOD(
                [],
                HRESULT,
                "CreateClassEnumerator",
                (["in"], POINTER(GUID), "clsidDeviceClass"),
                (["out"], POINTER(POINTER(IEnumMoniker)), "ppEnumMoniker"),
                (["in"], c_ulong, "dwFlags"),
            ),
        ]

    clsid_system_dev_enum = GUID("{62BE5D10-60EB-11d0-BD3B-00A0C911CE86}")
    clsid_video_input = GUID("{860BB310-5D01-11d0-BD3B-00A0C911CE86}")

    co_inited = False
    try:
        comtypes.CoInitialize()
        co_inited = True
    except OSError:
        # Already initialized on this thread with a different apartment model
        pass

    cameras: list[dict[str, Any]] = []
    try:
        dev_enum = comtypes.CoCreateInstance(clsid_system_dev_enum, interface=ICreateDevEnum)
        try:
            enum_mon = dev_enum.CreateClassEnumerator(byref(clsid_video_input), 0)
        except ctypes.COMError:
            return []
        if not enum_mon:
            return []
        idx = 0
        while True:
            mon, fetched = enum_mon.Next(1)
            if not fetched:
                break
            name = f"Camera {idx}"
            with suppress(Exception):
                bag = mon.BindToStorage(None, None, byref(IPropertyBag._iid_))
                var = comtypes.automation.VARIANT()
                val = bag.Read("FriendlyName", var, None)
                if isinstance(val, str) and val.strip():
                    name = val.strip()
            cameras.append({"index": idx, "name": name, "isDefault": idx == 0})
            idx += 1
    finally:
        if co_inited:
            with suppress(Exception):
                comtypes.CoUninitialize()
    return cameras


def list_cameras() -> list[dict[str, Any]]:
    """Return only cameras visible to the OS, with index matching OpenCV capture order."""
    if sys.platform == "win32":
        with suppress(Exception):
            return _list_dshow_cameras()

    # Cross-platform fallback: probe only openable indices
    found: list[dict[str, Any]] = []
    for idx in range(6):
        cap = cv2.VideoCapture(idx)
        try:
            if cap.isOpened():
                found.append(
                    {
                        "index": idx,
                        "name": "Default camera" if idx == 0 else f"Camera {idx}",
                        "isDefault": idx == 0,
                    }
                )
        finally:
            cap.release()
    return found


_SYNTHETIC_MICS = frozenset(
    {
        "microsoft sound mapper - input",
        "primary sound capture driver",
    }
)


def _find_hostapi_index(hostapis: list[dict[str, Any]], keyword: str) -> int | None:
    key = keyword.lower()
    for i, api in enumerate(hostapis):
        if key in str(api.get("name", "")).lower():
            return i
    return None


def _default_microphone_name(hostapis: list[dict[str, Any]], devices: list[dict[str, Any]]) -> str:
    """Resolve the true OS default microphone name (WASAPI gives full untruncated names)."""
    for keyword in ("wasapi", "mme", "core audio", "pulse", "alsa"):
        api_idx = _find_hostapi_index(hostapis, keyword)
        if api_idx is None:
            continue
        def_idx = hostapis[api_idx].get("default_input_device", -1)
        if isinstance(def_idx, int) and 0 <= def_idx < len(devices):
            name = str(devices[def_idx].get("name", "")).strip()
            if name and name.lower() not in _SYNTHETIC_MICS:
                return name
    with suppress(Exception):
        import sounddevice as sd

        default_in = sd.default.device[0]
        if isinstance(default_in, int) and 0 <= default_in < len(devices):
            name = str(devices[default_in].get("name", "")).strip()
            if name and name.lower() not in _SYNTHETIC_MICS:
                return name
    return ""


def list_microphones(refresh: bool = False) -> list[dict[str, Any]]:
    """Return only real OS-visible input microphones with default flag."""
    try:
        import sounddevice as sd

        if refresh:
            with suppress(Exception):
                sd._terminate()
                sd._initialize()
        hostapis = list(sd.query_hostapis())
        devices = list(sd.query_devices())
    except Exception:  # noqa: BLE001
        return []

    default_name = _default_microphone_name(hostapis, devices)
    preferred_apis: list[int] = []
    if sys.platform == "win32":
        # DirectSound has full untruncated Windows names and supports 16 kHz resampling cleanly
        for keyword in ("directsound", "wasapi", "mme"):
            idx = _find_hostapi_index(hostapis, keyword)
            if idx is not None:
                preferred_apis.append(idx)
    else:
        preferred_apis = list(range(len(hostapis)))

    chosen: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for api_idx in preferred_apis:
        api_mics: list[dict[str, Any]] = []
        for dev in devices:
            if dev.get("hostapi") != api_idx:
                continue
            if int(dev.get("max_input_channels", 0)) <= 0:
                continue
            name = str(dev.get("name", "")).strip()
            if not name or name.lower() in _SYNTHETIC_MICS:
                continue
            key = name.lower()
            if key in seen_names:
                continue
            seen_names.add(key)
            is_def = bool(default_name) and (
                key == default_name.lower() or default_name.lower().startswith(key)
            )
            api_mics.append({"name": name, "isDefault": is_def})
        if api_mics:
            chosen = api_mics
            break

    if chosen and not any(m["isDefault"] for m in chosen):
        chosen[0]["isDefault"] = True
    # Put OS default device first for clear UX
    chosen.sort(key=lambda m: (not m["isDefault"], m["name"].lower()))
    return chosen


def resolve_microphone_device(name: str | None) -> int | None:
    """Map a saved microphone name to a PortAudio input device index (or None for OS default)."""
    if not name or not name.strip():
        return None
    target = name.strip().lower()
    try:
        import sounddevice as sd

        hostapis = list(sd.query_hostapis())
        devices = list(sd.query_devices())
    except Exception:  # noqa: BLE001
        return None

    api_order: list[int] = []
    if sys.platform == "win32":
        for keyword in ("directsound", "mme", "wasapi"):
            idx = _find_hostapi_index(hostapis, keyword)
            if idx is not None:
                api_order.append(idx)
    for idx in range(len(hostapis)):
        if idx not in api_order:
            api_order.append(idx)

    # Exact match in preferred API order first
    for api_idx in api_order:
        for dev_idx, dev in enumerate(devices):
            if dev.get("hostapi") != api_idx or int(dev.get("max_input_channels", 0)) <= 0:
                continue
            dev_name = str(dev.get("name", "")).strip().lower()
            if dev_name == target:
                return dev_idx

    # Prefix match (handles MME 31-char truncation)
    for api_idx in api_order:
        for dev_idx, dev in enumerate(devices):
            if dev.get("hostapi") != api_idx or int(dev.get("max_input_channels", 0)) <= 0:
                continue
            dev_name = str(dev.get("name", "")).strip().lower()
            if dev_name and (target.startswith(dev_name) or dev_name.startswith(target)):
                return dev_idx

    return None


def list_devices(refresh: bool = False) -> dict[str, list[dict[str, Any]]]:
    """Return OS-visible cameras and microphones."""
    return {
        "cameras": list_cameras(),
        "microphones": list_microphones(refresh=refresh),
    }
