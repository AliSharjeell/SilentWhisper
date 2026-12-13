from threading import Event

import numpy as np

from lipreader.stream import Prediction, Segmenter
from lipreader.video import sample
from lipreader.vision import Mouth
from lipreader.worker import Decoder


def observation(n):
    return Mouth(
        np.full((88, 88), n % 256, np.uint8), np.array([n % 2 * 0.1, 0, 0, 0, 0]), (0, 0), 80
    )


def test_rest_does_not_trigger_speech():
    segment = Segmenter()
    assert not any(segment.step(observation(0)) for _ in range(200))
    assert segment.finish() is None


def test_draft_then_final_after_a_pause():
    segment = Segmenter()
    windows = [segment.step(observation(n)) for n in range(50)]
    windows += [segment.step(observation(0)) for _ in range(40)]
    events = [w for w in windows if w]
    assert len(events) > 2
    assert [w.final for w in events].count(True) == 1
    assert events[-1].final and not segment.active


def test_tracking_loss_flushes_once():
    segment = Segmenter()
    for n in range(35):
        segment.step(observation(n))
    events = [segment.step(None) for _ in range(30)]
    assert sum(w is not None and w.final for w in events) == 1


def test_long_session_has_bounded_windows_and_contiguous_coverage():
    segment = Segmenter()
    frames = 950
    windows = [segment.step(observation(n)) for n in range(frames)]
    windows.append(segment.finish())
    parts = [w.crops[w.start : w.stop, 0, 0] for w in windows if w and w.final]
    np.testing.assert_array_equal(np.concatenate(parts), np.arange(frames) % 256)
    assert all(len(w.crops) <= segment.limit for w in windows if w)


def test_resampling_uses_timestamps_and_breaks_on_camera_stall():
    sampled = list(sample((i / 30, i) for i in range(30)))
    assert len(sampled) == 25
    assert sampled[0][1] == 0 and sampled[-1][1] == 29
    assert (4, None) in list(sample(iter([(0, 0), (4, 1)])))


def test_decoder_drops_only_stale_drafts():
    started = Event()
    release = Event()
    events = []

    class FakeWindow:
        def __init__(self, final):
            self.final = final

        def recognize(self, reader, english):
            started.set()
            assert release.wait(3)
            return Prediction([], "")

    decoder = Decoder(None, events.append, None)
    decoder.submit(FakeWindow(False), 1)
    assert started.wait(3)
    for i in range(2, 7):
        decoder.submit(FakeWindow(i % 3 == 0), i)
    release.set()
    decoder.close()
    assert [(e.at, e.final) for e in events] == [(1, False), (3, True), (6, True)]
