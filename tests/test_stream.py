from threading import Event
from time import perf_counter, sleep

import numpy as np

from lipreader.attention import Hypothesis
from lipreader.faint_whisper import WhisperAcoustics
from lipreader.live import listen
from lipreader.model import FPS
from lipreader.stream import Prediction, Segmenter, Window
from lipreader.video import UniformSampler, sample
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


def test_boundary_frame_counts_cover_every_frame_once():
    """SW 2.1 §Verification: 159, 160, 161, 271, 272, 273 active frames with stop & no pause."""
    for total in (159, 160, 161, 271, 272, 273, 300):
        seg = Segmenter()
        finals = []
        for n in range(total):
            w = seg.step(observation(n), timestamp=n / float(FPS))
            if w and w.final:
                finals.append(w)
        tail = seg.finish()
        if tail:
            finals.append(tail)
        assert finals, f"Expected final windows for total={total}"
        parts = [w.crops[w.start : w.stop, 0, 0] for w in finals]
        np.testing.assert_array_equal(np.concatenate(parts), np.arange(total) % 256)
        # Check absolute ownership contiguity: every owned range abuts the previous one.
        expected_start = 0
        for w in finals:
            assert w.own_abs_start == expected_start
            expected_start = w.own_abs_stop
        assert expected_start == total


def test_uniform_sampler_24_30_60_fps_with_jitter_and_stall():
    """SW 2.1 §2: continuous 10s source at 24/30/60 fps yields 250 ± 1 uniform 25 Hz samples."""
    rng = np.random.default_rng(123)
    for src_fps in (24.0, 30.0, 60.0):
        sampler = UniformSampler(fps=FPS)
        n_src = round(src_fps * 10.0)
        ticks = []
        t = 0.0
        for i in range(n_src):
            jitter = float(rng.uniform(-0.004, 0.004)) if i > 0 else 0.0
            ts = max(t + 1e-4, i / src_fps + jitter) if i > 0 else 0.0
            t = ts
            ticks.extend(sampler.push(ts, i))
        ticks.extend(sampler.flush())
        assert abs(len(ticks) - 250) <= 1, f"src_fps={src_fps} produced {len(ticks)} samples"
        assert sampler.discontinuities == 0

    # Camera stall > 0.3s must emit an explicit None discontinuity rather than stretching crops.
    stalled = UniformSampler(fps=FPS)
    out = stalled.push(0.0, "a") + stalled.push(0.04, "b") + stalled.push(1.0, "c") + stalled.flush()
    assert stalled.discontinuities == 1
    assert any(tick.discontinuity and tick.frame is None for tick in out)


def test_overlap_window_uses_hybrid_alignment_and_preserves_very_very():
    """SW 2.1 §4: overlapping final windows run Hybrid Attention + CTC monotonic ownership."""
    tokens = ["<blank>", "<unk>", "▁hello", "▁very", "▁good", "<eos>"]

    class OverlapReader:
        attention = object()

        def __init__(self):
            self.tokens = tokens

        def predict_features(self, crops):
            t = len(crops)
            lp = np.full((t, len(tokens)), -8.0, dtype=np.float32)
            lp[:, 0] = -0.05
            # Place words across [0..160): hello@10, very@130, very@138 (after cut 136), good@150
            for frame, tok in ((10, 2), (130, 3), (138, 3), (150, 4)):
                if frame < t:
                    lp[frame, tok] = -0.02
                    lp[frame, 0] = -6.0
            return np.zeros((1, t, 8), dtype=np.float32), lp

        def decode_hybrid_hyps(self, _enc, _lp, beam_size=4):
            return [Hypothesis("hello very very good", (2, 3, 3, 4), -1.0, -1.0, -0.8)]

    crops = np.zeros((160, 88, 88), dtype=np.uint8)
    # Default overlap path keeps fast timestamped CTC on v2.0.0 weights (safe fallback).
    p_ctc = Window(crops, True, start=0, stop=136).recognize(OverlapReader())
    assert p_ctc.branch == "ctc_final"
    assert p_ctc.ranked == "hello very"

    # SW3 visual reader automatically enables hybrid overlap alignment by default!
    class SW3OverlapReader(OverlapReader):
        model_version = "sw3"

    p_sw3 = Window(crops, True, start=0, stop=136).recognize(SW3OverlapReader())
    assert p_sw3.branch == "hybrid_overlap"
    assert p_sw3.ranked == "hello very"

    # Opt-in hybrid overlap path owns [0, 136): should emit "hello very" via monotonic alignment.
    p1 = Window(crops, True, start=0, stop=136, use_hybrid_overlap=True).recognize(OverlapReader())
    assert p1.branch == "hybrid_overlap"
    assert p1.ranked == "hello very"

    # Second window starts at 112 (so local_start=24 corresponds to abs 136): emits "very good".
    class SecondWindowReader(OverlapReader):
        def predict_features(self, crops):
            t = len(crops)
            lp = np.full((t, len(tokens)), -8.0, dtype=np.float32)
            lp[:, 0] = -0.05
            # Shifted by -112: very@18 (<24, already owned), very@26 (>=24), good@38 (>=24)
            for frame, tok in ((18, 3), (26, 3), (38, 4)):
                lp[frame, tok] = -0.02
                lp[frame, 0] = -6.0
            return np.zeros((1, t, 8), dtype=np.float32), lp

        def decode_hybrid_hyps(self, _enc, _lp, beam_size=4):
            return [Hypothesis("very very good", (3, 3, 4), -0.8, -0.8, -0.7)]

    p2 = Window(
        np.zeros((60, 88, 88), dtype=np.uint8), True, start=24, stop=None, use_hybrid_overlap=True
    ).recognize(SecondWindowReader())
    assert p2.branch == "hybrid_overlap"
    assert p2.ranked == "very good"
    assert f"{p1.ranked} {p2.ranked}" == "hello very very good"


def test_bystander_audio_blocked_when_visual_ctc_empty_without_articulation():
    """SW 2.1 §5: empty CTC with static face must NOT rescue bystander TV speech."""
    tokens = ["<blank>", "<unk>", "▁hello", "<eos>"]

    class EmptyCTCReader:
        attention = object()

        def __init__(self):
            self.tokens = tokens

        def predict_features(self, crops):
            lp = np.full((len(crops), len(tokens)), -10.0, dtype=np.float32)
            lp[:, 0] = -0.01
            return np.zeros((1, len(crops), 8), dtype=np.float32), lp

        def decode_hybrid_hyps(self, _enc, _lp, beam_size=4):
            return []

    crops = np.zeros((25, 88, 88), dtype=np.uint8)
    ac = WhisperAcoustics(0.01, 0.5, 0.2, True)
    # Static/smiling user near TV (moving_frames=2) -> blocked!
    blocked = Window(
        crops, True, audio_hints=(("welcome back to the news", -0.30),), acoustics=ac, moving_frames=2
    ).recognize(EmptyCTCReader())
    assert blocked.ranked == ""
    assert blocked.branch == "bystander_blocked"

    # Genuine articulating whisper (moving_frames=12, strong conf -0.45) -> rescued!
    rescued = Window(
        crops, True, audio_hints=(("open the file", -0.45),), acoustics=ac, moving_frames=12
    ).recognize(EmptyCTCReader())
    assert rescued.ranked == "open the file"
    assert rescued.branch == "audio_rescue"


def test_whisper_runs_off_capture_thread_and_boost_off_never_opens_mic(monkeypatch):
    """SW 2.1 §3: slow Whisper never stalls capture; Boost off never opens microphone."""
    import lipreader.live as live_mod

    mic_opens = 0

    class ExplodingMonitor:
        def __init__(self, *a, **kw):
            nonlocal mic_opens
            mic_opens += 1

        def start(self):
            return False

    monkeypatch.setattr(live_mod, "FaintWhisperMonitor", ExplodingMonitor)

    class DummyTracker:
        def reset(self):
            pass

        def close(self):
            pass

        def track(self, frame_idx):
            return observation(frame_idx)

    class SlowWhisperReader:
        attention = None

        def __init__(self):
            self.tokens = ["<blank>", "<unk>", "▁ok", "<eos>"]

        def predict(self, crops):
            lp = np.full((len(crops), 4), -8.0, dtype=np.float32)
            lp[:, 0] = -0.05
            lp[len(crops) // 2, 2] = -0.02
            return lp

    capture_finished_at = 0.0
    whisper_called = Event()

    class SlowASR:
        available = True

        def transcribe_detailed(self, _pcm):
            whisper_called.set()
            sleep(0.25)
            from lipreader.faint_whisper import WhisperResult

            return WhisperResult("ok", -0.2)

    frames_in = [(i / float(FPS), i if i < 20 else 0) for i in range(40)]
    stop = Event()
    captions = []

    def source_gen():
        nonlocal capture_finished_at
        yield from frames_in
        capture_finished_at = perf_counter()

    t0 = perf_counter()
    listen(
        SlowWhisperReader(),
        None,
        captions.append,
        stop,
        tracker=DummyTracker(),
        faint_whisper=False,
        frame_source=source_gen(),
        whisper_asr=SlowASR(),
    )
    assert mic_opens == 0, "Microphone must never be opened when faint_whisper=False"
    assert (capture_finished_at - t0) < 0.2, "Capture loop must finish without blocking on decoder"
    assert any(c.final for c in captions)


def test_smollm_rescoring_resolves_homophenes_without_favoring_truncation():
    """SW4 Track A1: length-centered SmolLM2 rescoring fixes homophenes without preferring short cuts."""
    tokens = ["<blank>", "<unk>", "▁hello", "<eos>"]

    class TwoCandReader:
        attention = object()

        def __init__(self, hyps):
            self.tokens = tokens
            self._hyps = hyps

        def predict_features(self, crops):
            lp = np.full((len(crops), len(tokens)), -8.0, dtype=np.float32)
            lp[:, 0] = -0.05
            lp[5, 2] = -0.02
            lp[5, 0] = -6.0
            return np.zeros((1, len(crops), 8), dtype=np.float32), lp

        def decode_hybrid_hyps(self, _enc, _lp, beam_size=4):
            return list(self._hyps)

    class MapScorer:
        def __init__(self, table):
            self._table = table

        def scores(self, texts):
            return [self._table.get(t, -40.0) for t in texts]

    crops = np.zeros((30, 88, 88), dtype=np.uint8)

    # Case 1: Near-tied homophene beams — natural English phrase ("open the file") beats
    # visually similar nonsense ("open the pile") under SmolLM2 rescoring.
    homophene_reader = TwoCandReader(
        [
            Hypothesis("open the pile", (2,), -2.0, -2.0, -2.10),
            Hypothesis("open the file", (2,), -2.1, -2.1, -2.35),
        ]
    )
    homophene_lm = MapScorer({"open the pile": -18.5, "open the file": -7.2})
    pred = Window(crops, True).recognize(homophene_reader, english=homophene_lm)
    assert pred.ranked == "open the file"

    # Case 2: Complete natural 4-word utterance vs truncated 1-word deletion —
    # length-centered rescoring (+2.5 nat/word over nw**0.45) must NOT let a 1-word stub
    # override a fluent complete sentence.
    trunc_reader = TwoCandReader(
        [
            Hypothesis("what is your name", (2,), -2.0, -2.0, -2.20),
            Hypothesis("what", (2,), -2.3, -2.3, -2.25),
        ]
    )
    trunc_lm = MapScorer({"what is your name": -8.0, "what": -4.0})
    pred_full = Window(crops, True).recognize(trunc_reader, english=trunc_lm)
    assert pred_full.ranked == "what is your name"
