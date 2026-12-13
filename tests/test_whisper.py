import numpy as np

from lipreader.adaptation import Adapter
from lipreader.stream import Segmenter, Window
from lipreader.vision import Mouth
from training.whispers import segments


def quiet(n):
    return Mouth(
        np.zeros((88, 88), np.uint8),
        np.array([0.026 * (n % 2), 0, 0, 0, 0]),
        (0, 0),
        80,
    )


def test_whisper_mode_catches_small_movements_and_pauses():
    standard = Segmenter()
    sensitive = Segmenter(whisper=True)
    samples = [quiet(n) for n in range(32)] + [quiet(0)] * 42
    assert all(standard.step(item) is None for item in samples)
    windows = [w for item in samples if (w := sensitive.step(item))]
    assert any(not window.final for window in windows)
    assert all(window.whisper for window in windows)
    assert windows[-1].final and not sensitive.active


def test_still_lips_stay_quiet_in_whisper_mode():
    segment = Segmenter(whisper=True)
    assert all(segment.step(quiet(0)) is None for _ in range(200))


def test_learned_adjustment_changes_probabilities_and_normalizes():
    rng = np.random.default_rng(37)
    scores = rng.normal(size=(35, 80)).astype(np.float32)
    scores -= np.log(np.exp(scores).sum(axis=1, keepdims=True))
    originals = scores.copy()
    frames = rng.integers(0, 255, size=(35, 88, 88), dtype=np.uint8)
    net = Adapter(["<blank>"] + ["▁TEST"] * 79)
    adjusted = net(scores, frames)
    np.testing.assert_array_equal(scores, originals)
    assert not np.allclose(scores, adjusted)
    np.testing.assert_allclose(np.exp(adjusted).sum(axis=1), 1, atol=1e-5)


def test_normal_mode_avoids_whisper_model():
    class Reader:
        tokens = ("<blank>", "<unk>", "▁ONE", "▁TWO", "<eos>")

        def predict(self, frames):
            return np.array([[-10, -10, 0, -10, -10]])

        def adapt(self, logits, frames):
            return np.array([[-10, -10, -10, 0, -10]])

    frames = np.zeros((1, 88, 88))
    assert Window(frames, True).recognize(Reader()).raw == "one"
    assert Window(frames, True, whisper=True).recognize(Reader()).raw == "two"


def test_training_never_overlaps_held_out_whisper_section(tmp_path):
    import json

    path = tmp_path / "source.jsonl"
    flags = np.zeros(5000, dtype=bool)
    flags[500:650] = True
    np.save(path.with_suffix(".periodic.npy"), flags)
    rows = []
    for time in (1, 10, 78, 79, 85):
        words = [[time + i, time + i + 1, 0.98, "word"] for i in range(3)]
        rows.append({"words": words, "logprob": -0.1, "compression": 1, "no_speech": 0})
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert [row[2] for row in segments(path)] == ["train", "test"]
