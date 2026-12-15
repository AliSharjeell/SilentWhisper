"""Unit tests for OS camera and microphone enumeration helpers."""

from lipreader.devices import list_devices, resolve_microphone_device


def test_list_devices_shape():
    result = list_devices()
    assert isinstance(result["cameras"], list)
    assert isinstance(result["microphones"], list)
    for cam in result["cameras"]:
        assert isinstance(cam["index"], int)
        assert isinstance(cam["name"], str)
        assert isinstance(cam["isDefault"], bool)
    for mic in result["microphones"]:
        assert isinstance(mic["name"], str)
        assert isinstance(mic["isDefault"], bool)


def test_resolve_microphone_empty_returns_default():
    assert resolve_microphone_device("") is None
    assert resolve_microphone_device(None) is None
    assert resolve_microphone_device("   ") is None
