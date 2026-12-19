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


def test_multi_model_catalog_and_safe_shared_file_deletion(tmp_path):
    """Deleting a non-active model frees only its unique files and protects shared weights."""
    # Seed dummy files matching exact sizes for sw3-pro, sw3-flash, and sw1
    needed = set()
    for mid in ("sw3-pro", "sw3-flash", "sw1"):
        for _base, _remote, _digest, local_name, size, _mirror in assets.model_file_specs(mid):
            needed.add((local_name, size))
    for local_name, size in needed:
        p = tmp_path / local_name
        with p.open("wb") as f:
            f.truncate(size)

    catalog = {m["id"]: m for m in assets.list_model_catalog(tmp_path, active_model="sw3-pro")}
    assert catalog["sw3-pro"]["installed"] and catalog["sw3-pro"]["active"]
    assert not catalog["sw3-pro"]["canDelete"]
    assert catalog["sw3-flash"]["installed"] and catalog["sw3-flash"]["canDelete"]
    assert not catalog["sw2"]["installed"]
    assert catalog["sw1"]["installed"] and catalog["sw1"]["canDelete"]
    # Flash shares visual + English weights with Pro, so its uniqueBytes is ONLY base_en (~178.8 MB)
    assert 170_000_000 < catalog["sw3-flash"]["uniqueBytes"] < 185_000_000

    # Refuses to delete active model
    with pytest.raises(ValueError, match="Switch to another model"):
        assets.delete_model_bundle("sw3-pro", tmp_path, active_model="sw3-pro")

    # Deleting sw3-flash frees base_en files while keeping sw3-pro & sw1 100% intact!
    res = assets.delete_model_bundle("sw3-flash", tmp_path, active_model="sw3-pro")
    assert res["deleted"] == "sw3-flash"
    assert res["freedBytes"] == catalog["sw3-flash"]["uniqueBytes"]
    assert assets.models_ready(tmp_path, "sw3-pro")
    assert not assets.models_ready(tmp_path, "sw3-flash")
    assert assets.models_ready(tmp_path, "sw1")
    # Shared sw3 visual encoder is still intact
    assert (tmp_path / "sw3_encoder_ctc.int8.onnx").is_file()
    assert not (tmp_path / "sw3_base_en_encoder.int8.onnx").is_file()


def test_grid1_install_is_incremental_and_keeps_pro(tmp_path):
    assert assets.DEFAULT_MODEL_ID == "sw35"
    pro = {s[3]: s for s in assets.model_file_specs("sw3-pro")}
    new = {s[3]: s for s in assets.model_file_specs("sw35")}
    unique = new.keys() - pro.keys()
    assert unique == {"sw35_encoder_ctc.int8.onnx", "sw35_decoder_attn.int8.onnx"}
    for name in new.keys() & pro.keys():
        assert new[name] == pro[name]
    for name, spec in pro.items():
        with (tmp_path / name).open("wb") as f:
            f.truncate(spec[4])
    assert assets.missing_bytes_fast(tmp_path, "sw35") == 421_037_864
    for name in unique:
        assert new[name][0].endswith("/SilentWhisper3.5/resolve/main")
        with (tmp_path / name).open("wb") as f:
            f.truncate(new[name][4])
    assets.delete_model_bundle("sw35", tmp_path, active_model="sw3-pro")
    assert assets.models_ready(tmp_path, "sw3-pro")
    assert not assets.models_ready(tmp_path, "sw35")
