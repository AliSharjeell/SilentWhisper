import hashlib
from io import BytesIO

import pytest

from lipreader import assets


def test_offline_start_with_valid_cache(tmp_path, monkeypatch):
    data = b"already here"
    (tmp_path / "model").write_bytes(data)
    monkeypatch.setattr(assets, "FILES", {"model": hashlib.sha256(data).hexdigest()})
    monkeypatch.setattr(assets, "urlopen", lambda *a, **kw: pytest.fail("unexpected network use"))
    assets.ensure_models(tmp_path)


def test_reject_bad_download_without_overwriting_cache(tmp_path, monkeypatch):
    target = tmp_path / "model"
    target.write_bytes(b"old")
    monkeypatch.setattr(assets, "FILES", {"model": hashlib.sha256(b"expected").hexdigest()})
    monkeypatch.setattr(assets, "urlopen", lambda *a, **kw: BytesIO(b"corrupted"))
    with pytest.raises(ValueError, match="SHA-256"):
        assets.ensure_models(tmp_path)
    assert target.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]


def test_parallel_ranged_download_reassembles_and_verifies(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 400  # 102,400 bytes
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(assets, "RANGE_THRESHOLD", 1024)
    monkeypatch.setattr(assets, "CHUNK_SIZE", 4096)
    monkeypatch.setattr(assets, "FILES", {"big.onnx": (digest, "big.onnx", len(payload))})

    class FakeRangeResponse(BytesIO):
        def __init__(self, data: bytes, start: int, end: int, total: int):
            super().__init__(data)
            self.status = 206
            self.headers = {"Content-Range": f"bytes {start}-{end}/{total}"}

        def geturl(self):
            return "https://cdn.example/big.onnx"

    def fake_urlopen(req, timeout=60):
        header = req.get_header("Range") if hasattr(req, "get_header") else None
        assert header and header.startswith("bytes=")
        start_s, end_s = header[6:].split("-")
        start, end = int(start_s), int(end_s)
        return FakeRangeResponse(payload[start : end + 1], start, end, len(payload))

    monkeypatch.setattr(assets, "urlopen", fake_urlopen)
    seen = []
    assets.ensure_models(tmp_path, on_progress=lambda name, done, total: seen.append((done, total)))
    assert (tmp_path / "big.onnx").read_bytes() == payload
    assert seen and seen[-1] == (len(payload), len(payload))
