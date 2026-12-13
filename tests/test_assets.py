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
