"""Unit tests for Silent Whisper 4 data contracts, speaker-safe stitching, and prompt isolation."""

from __future__ import annotations

import numpy as np
import pytest

from lipreader.lab import DEFAULT_PROMPTS, PACK2_PROMPTS, PACK3_PROMPTS
from lipreader.v4_prompts import (
    V4_MODE_GAP_PROMPTS,
    V4_SESSION_A_PROMPTS,
    V4_SESSION_B_PROMPTS,
    V4_SESSION_C_PROMPTS,
)
from training.v4_contracts import (
    assert_required_sources,
    audit_split_isolation,
    can_stitch_records,
    content_hash,
    detect_critical_errors,
    evaluate_pilot_quality,
    infer_explicit_metadata,
    make_stitch_key,
    paired_speaker_bootstrap,
)


def test_stormhacks_p1_and_p2_cannot_be_stitched_despite_shared_prefix():
    p1 = infer_explicit_metadata(
        {
            "prompt_id": "storm_p1_001",
            "speaker": "p1",
            "session_key": "storm_p1",
            "source": "stormhacks_silent",
        }
    )
    p2 = infer_explicit_metadata(
        {
            "prompt_id": "storm_p2_001",
            "speaker": "p2",
            "session_key": "storm_p2",
            "source": "stormhacks_silent",
        }
    )
    p1_other = infer_explicit_metadata(
        {
            "prompt_id": "storm_p1_002",
            "speaker": "p1",
            "session_key": "storm_p1",
            "source": "stormhacks_silent",
        }
    )

    assert p1["speaker_id"] == "storm_p1"
    assert p2["speaker_id"] == "storm_p2"
    assert make_stitch_key(p1) != make_stitch_key(p2)
    assert can_stitch_records(p1, p2) is False
    assert can_stitch_records(p1, p1_other) is True


def test_stitching_skipped_when_any_required_key_is_missing_or_disallowed():
    full = {
        "speaker_id": "spk_01",
        "session_id": "sess_a",
        "camera_id": "cam_0",
        "mode": "silent",
    }
    assert make_stitch_key(full) == "spk_01|sess_a|cam_0|silent"

    for key in ("speaker_id", "session_id", "camera_id", "mode"):
        partial = dict(full)
        partial.pop(key)
        assert make_stitch_key(partial) is None
        assert can_stitch_records(full, partial) is False

    blocked = {**full, "allow_stitch": False}
    assert make_stitch_key(blocked) is None
    assert can_stitch_records(full, blocked) is False

    diff_mode = {**full, "mode": "faint_whisper"}
    assert can_stitch_records(full, diff_mode) is False


def test_v4_prompt_packs_are_strictly_disjoint_from_each_other_and_legacy_packs():
    legacy = DEFAULT_PROMPTS + PACK2_PROMPTS + PACK3_PROMPTS
    report = audit_split_isolation(
        {
            "legacy_packs": legacy,
            "v4_session_a": V4_SESSION_A_PROMPTS,
            "v4_session_b": V4_SESSION_B_PROMPTS,
            "v4_session_c_sealed": V4_SESSION_C_PROMPTS,
            "v4_mode_gap": V4_MODE_GAP_PROMPTS,
        },
        require_disjoint_prompts=True,
        require_disjoint_families=True,
        require_disjoint_speakers=False,
    )
    assert report.ok, f"Prompt pack leakage detected: {report.violations}"

    # Verify exact Session A / B / C / Mode-Gap counts per docs/silent-whisper-4.md.
    speech_a = [p for p in V4_SESSION_A_PROMPTS if p["text"].strip()]
    idle_a = [p for p in V4_SESSION_A_PROMPTS if not p["text"].strip()]
    assert len(speech_a) == 60
    assert len(idle_a) == 2
    assert sum(1 for p in speech_a if p["calibrationBucket"] == 10) == 10
    assert sum(1 for p in speech_a if p["calibrationBucket"] <= 30) == 30
    assert sum(1 for p in speech_a if p["calibrationBucket"] <= 60) == 60
    assert len(V4_SESSION_B_PROMPTS) == 30
    assert len(V4_SESSION_C_PROMPTS) == 60
    assert len(V4_MODE_GAP_PROMPTS) == 20


def test_split_isolation_catches_prompt_speaker_family_and_hash_leakage():
    h = content_hash(np.zeros((12, 88, 88), dtype=np.uint8))
    train = [
        {
            "text": "Push to staging",
            "prompt_family": "fam_staging",
            "speaker_id": "spk_a",
            "source_hash": h,
            "source": "pilot",
        }
    ]
    dev = [
        {
            "text": "push to staging!",
            "prompt_family": "fam_staging",
            "speaker_id": "spk_a",
            "source_hash": h,
            "source": "pilot",
        }
    ]
    report = audit_split_isolation(
        {"train": train, "dev": dev},
        require_disjoint_prompts=True,
        require_disjoint_families=True,
        require_disjoint_speakers=True,
    )
    assert report.ok is False
    assert len(report.prompt_overlaps) == 1
    assert len(report.family_overlaps) == 1
    assert len(report.speaker_overlaps) == 1
    assert len(report.hash_overlaps) == 1


def test_assert_required_sources_fails_loudly_on_dropout():
    assert_required_sources({"stormhacks": 150, "heard": 17}, {"stormhacks": 100, "heard": 10})
    with pytest.raises(RuntimeError, match="heard"):
        assert_required_sources({"stormhacks": 150, "heard": 0}, {"stormhacks": 100, "heard": 1})


def test_detect_critical_errors_negations_numbers_and_identifiers():
    neg = detect_critical_errors("do not push this release to staging", "push this release to staging")
    assert neg["critical"] is True
    assert neg["negationFlip"] is True

    num = detect_critical_errors("change port 5173 to 5174", "change port 5173 to 5175")
    assert num["critical"] is True
    assert num["numberMismatch"] is True

    ident = detect_critical_errors("check user_id and userId now", "check user now")
    assert ident["critical"] is True
    assert "user_id" in ident["missingIdentifiers"]
    assert "userId" in ident["missingIdentifiers"]

    ok = detect_critical_errors("check userId on port five", "check user id on port five")
    assert ok["critical"] is False


def test_paired_speaker_bootstrap_and_pilot_quality_gates():
    pairs = {f"spk_{i}": (45.0 + i, 35.0 + i) for i in range(10)}
    boot = paired_speaker_bootstrap(pairs, n_resamples=2000, seed=7)
    assert boot["meanDiff"] == pytest.approx(-10.0, abs=1e-4)
    assert boot["ciHigh"] < -5.0

    good = evaluate_pilot_quality([72.0, 68.0, 70.0], tracked_frames=96, total_frames=100, residual_sync_frames=1.0)
    assert good["accepted"] is True

    bad = evaluate_pilot_quality([42.0, 44.0], tracked_frames=80, total_frames=100, residual_sync_frames=3.5)
    assert bad["accepted"] is False
    assert len(bad["reasons"]) == 3


def test_sw4_trainer_stormhacks_grouping_and_calibration_buckets():
    from training.kaggle.sw4_visual_v4.train_sw4_visual import (
        build_stormhacks_entry,
        select_calibration_subset,
    )

    k1, m1, t1 = build_stormhacks_entry({"prompt_id": "storm_p1_012", "speaker": "p1", "source": "stormhacks_silent"})
    k2, m2, t2 = build_stormhacks_entry({"prompt_id": "storm_p2_012", "speaker": "p2", "source": "stormhacks_silent"})
    assert k1 is not None and k2 is not None and k1 != k2
    assert m1 == 8 and m2 == 8
    assert t1 == "stormhacks_storm_p1" and t2 == "stormhacks_storm_p2"

    sub10 = select_calibration_subset(V4_SESSION_A_PROMPTS, 10)
    sub30 = select_calibration_subset(V4_SESSION_A_PROMPTS, 30)
    sub60 = select_calibration_subset(V4_SESSION_A_PROMPTS, 60)
    assert sum(1 for r in sub10 if r["text"].strip()) == 10
    assert sum(1 for r in sub30 if r["text"].strip()) == 30
    assert sum(1 for r in sub60 if r["text"].strip()) == 60
