import json

import numpy as np
import pytest

from training import publish_calibration as export
from training.sw4_adapter import PACKS, load, validate
from training.sw4_study import BASE, choose, select


def test_calibration_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "ROOT", tmp_path)
    all_records = []
    for key, prompts in PACKS.items():
        folder = tmp_path / key
        folder.mkdir()
        samples = []
        for index, p in enumerate(prompts, 1):
            path = folder / (p["id"] + ".npy")
            np.save(path, np.full((4, 88, 88), len(all_records) + index, dtype=np.uint8))
            samples.append(
                {
                    **p,
                    "clipIndex": index,
                    "target": p["text"],
                    "session_id": key,
                    "camera_id": "cam_0",
                    "speaker_id": "one",
                    "mode": "silent",
                    "cropsFile": str(path),
                }
            )
        report = folder / "report.json"
        report.write_text(json.dumps({"samples": samples}))
        records = export.collect(key)
        all_records.extend((r["meta"], r["arr88"]) for r in records)
        archive = folder / "clips.tar"
        export.write_calibration_tar(records, archive)
        rows = load(archive, key)
        if key == "A":
            for n in (10, 30, 60):
                assert len([r for r in rows if r["reference"] and 0 < r["bucket"] <= n]) == n
        samples[0]["audioFile"] = "unexpected"
        report.write_text(json.dumps({"samples": samples}))
        with pytest.raises(ValueError, match="Audio"):
            export.collect(key)
    validate(all_records, "ABC")
    with pytest.raises(ValueError, match="Missing"):
        validate(all_records[:-1], "ABC")
    with pytest.raises(ValueError, match="repeated"):
        validate(all_records + [all_records[0]], "ABC")


def test_no_generated_text_or_silence_filling():
    assert choose([], "", BASE) == ""
    candidates = [("a", 1.0, -6.0), ("b", 0.9, -2.0)]
    assert choose(candidates, "a", BASE) == "b"
    assert choose(candidates, "a", "lm18-vote") in ("a", "b")


def test_conservative_selection():
    score = {"edits": 5, "exact": 2, "critical": 0, "idleErrors": 0}
    results = {
        "0": {BASE: score},
        "10": {BASE: {**score, "edits": 1, "critical": 1}},
        "30": {BASE: {**score, "edits": 3}},
        "60": {BASE: {**score, "edits": 3}},
    }
    assert select(results) == {"size": 30, "policy": BASE}
