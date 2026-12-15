import numpy as np

from lipreader.stream import Segmenter
from lipreader.vision import Mouth, normalize_lighting


def _jaw_only_obs(frame_idx: int, jaw_drop: float) -> Mouth:
    return Mouth(
        np.full((88, 88), frame_idx % 256, np.uint8),
        np.zeros(5, dtype=np.float32),
        (320.0, 240.0),
        80.0,
        jaw=np.array([jaw_drop, 0.0, jaw_drop * 0.5, jaw_drop * 0.8], dtype=np.float32),
    )


def test_jaw_motion_triggers_speech_even_with_subtle_lips():
    seg = Segmenter()
    # Lips completely still, only jaw opens/closes as in subtle silent speech
    windows = [seg.step(_jaw_only_obs(i, 0.06 if i % 2 else 0.0)) for i in range(30)]
    windows += [seg.step(_jaw_only_obs(30 + i, 0.0)) for i in range(20)]
    events = [w for w in windows if w is not None]
    assert any(not w.final for w in events), "Expected live draft triggered by jaw motion"
    assert any(w.final for w in events), "Expected final window after jaw returns to rest"


def test_fast_200wpm_draft_cadence_and_snap_pause():
    seg = Segmenter()
    # Fast speech burst (20 frames = 0.8s -> 2-3 words at 200+ WPM) followed by clean silence
    drafts = 0
    final_frame = None
    for i in range(22):
        w = seg.step(_jaw_only_obs(i, 0.08 if i % 2 else 0.0))
        if w and not w.final:
            drafts += 1
    assert drafts >= 1, "Expected at least one fast live draft inside 0.88s"
    for j in range(18):
        w = seg.step(_jaw_only_obs(22 + j, 0.0))
        if w and w.final:
            final_frame = j
            break
    assert final_frame is not None and final_frame <= 15, (
        f"Expected snap-shut pause commit <= 600ms (15 frames), got {final_frame}"
    )


def test_adaptive_lighting_enhances_low_light_without_corrupting_normal():
    dark = np.full((88, 88), 28, dtype=np.uint8)
    dark[20:60, 20:60] = 36
    enhanced = normalize_lighting(dark)
    assert enhanced.shape == (88, 88) and enhanced.dtype == np.uint8
    assert enhanced.std() >= dark.std()

    normal = np.linspace(40, 200, 88 * 88, dtype=np.uint8).reshape(88, 88)
    same = normalize_lighting(normal)
    np.testing.assert_array_equal(same, normal)
