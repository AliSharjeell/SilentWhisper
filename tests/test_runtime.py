"""Verify warm runtime reuse and configurable idle unload without hardware or model weights."""

from lipreader import bridge


class FakeTracker:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_runtime_pool_unloads_immediately_when_delay_is_zero(monkeypatch):
    events = []
    monkeypatch.setattr(bridge, "emit", lambda kind, **data: events.append((kind, data)))
    monkeypatch.setattr(bridge, "Reader", lambda: object())
    monkeypatch.setattr(bridge, "English", lambda: object())
    monkeypatch.setattr(bridge, "Tracker", FakeTracker)

    pool = bridge.RuntimePool(unload_minutes=0)
    r1, e1, t1 = pool.ensure_loaded(announce_loading=False)
    assert (r1, e1, t1) == (pool.reader, pool.english, pool.tracker)
    assert events[-1][0] == "ready"

    pool.begin_session(0)
    pool.end_session()
    assert pool.reader is None
    assert pool.english is None
    assert pool.tracker is None
    assert t1.closed
    assert events[-1][0] == "unloaded"

    # Re-acquiring wakes the pool cleanly.
    r2, e2, t2 = pool.ensure_loaded(announce_loading=True)
    assert r2 is not None and e2 is not None and t2 is not None and not t2.closed
    assert [kind for kind, _ in events[-2:]] == ["loading", "ready"]
    pool.shutdown()
    assert t2.closed


def test_runtime_pool_stays_warm_when_delay_is_positive_or_never(monkeypatch):
    events = []
    monkeypatch.setattr(bridge, "emit", lambda kind, **data: events.append((kind, data)))
    monkeypatch.setattr(bridge, "Reader", lambda: object())
    monkeypatch.setattr(bridge, "English", lambda: object())
    monkeypatch.setattr(bridge, "Tracker", FakeTracker)

    pool = bridge.RuntimePool(unload_minutes=5)
    r1, e1, t1 = pool.ensure_loaded(announce_loading=False)
    pool.begin_session(5)
    pool.end_session()
    assert pool.reader is r1 and pool.english is e1 and pool.tracker is t1
    assert pool._timer is not None

    pool.configure(-1)
    assert pool._timer is None
    assert pool.reader is r1

    pool.configure(0)
    assert pool.reader is None and t1.closed
    assert events[-1][0] == "unloaded"
    pool.shutdown()


def test_writer_coalesces_intermediate_drafts():
    written = []

    class FakeTarget:
        def update(self, text):
            written.append(text)

    writer = bridge.Writer()
    writer.target = FakeTarget()
    assert writer.queue("I")
    assert not writer.queue("I was")
    assert not writer.queue("What's up my name is Ali")
    writer.flush()
    assert written == ["What's up my name is Ali"]


def test_writer_rejects_stale_session_and_stops_after_disable():
    written = []

    class FakeTarget:
        def update(self, text):
            written.append(text)

    writer = bridge.Writer(session_id=7)
    writer.target = FakeTarget()
    assert not writer.queue("stale session text", session_id=6)
    assert writer.queue("live session text", session_id=7)
    writer.flush()
    assert written == ["live session text"]

    # Focus change disables writer -> zero subsequent writes.
    writer.disable(bridge.UnsafeTarget("Typing stopped when the active window changed."))
    assert not writer.queue("after focus switch", session_id=7)
    writer.flush()
    assert written == ["live session text"]


def test_replay_harness_three_modes_audio_branch_and_trace_privacy():
    """SW 2.1 §1 & §6: deterministic replay across whole/segmented/desktop with synced PCM."""
    import numpy as np

    from lipreader.attention import Hypothesis
    from lipreader.faint_whisper import SAMPLE_RATE, WhisperResult
    from lipreader.model import FPS
    from lipreader.replay import RecordingWriter, edit_breakdown, replay_turn
    from lipreader.vision import Mouth

    tokens = ["<blank>", "<unk>", "▁open", "▁file", "<eos>"]

    class ReplayReader:
        attention = object()

        def __init__(self):
            self.tokens = tokens

        def predict_features(self, crops):
            t = len(crops)
            lp = np.full((t, len(tokens)), -8.0, dtype=np.float32)
            lp[:, 0] = -0.05
            if t >= 10:
                lp[4, 2] = -0.02
                lp[4, 0] = -6.0
                lp[8, 3] = -0.02
                lp[8, 0] = -6.0
            return np.zeros((1, t, 8), dtype=np.float32), lp

        def decode_hybrid_hyps(self, _enc, _lp, beam_size=4):
            return [Hypothesis("open file", (2, 3), -4.0, -4.0, -4.0)]

        def score_sequence(self, _enc, _lp, toks):
            return Hypothesis("open file", tuple(toks), -4.0, -4.0, -4.0)

    class ReplayASR:
        available = True
        calls = 0

        def transcribe_detailed(self, pcm):
            self.calls += 1
            return WhisperResult("open file now", -0.15, termination="eot", content_tokens=3)

    # 30 active moving frames followed by 18 rest frames at 25 Hz (1.92s)
    obs = []
    for i in range(48):
        amp = 0.08 if (i < 30 and i % 2) else 0.0
        obs.append(
            (
                i / float(FPS),
                Mouth(np.full((88, 88), i % 256, np.uint8), np.array([amp, 0, 0, 0, 0]), (0, 0), 80),
            )
        )
    # Active faint whisper PCM matching the 1.92s window
    t_audio = np.arange(int(2.0 * SAMPLE_RATE), dtype=np.float32) / float(SAMPLE_RATE)
    pcm = (0.006 * np.sin(2.0 * np.pi * 3500.0 * t_audio)).astype(np.float32)

    for mode in ("whole", "segmented", "desktop"):
        asr = ReplayASR()
        writer = RecordingWriter()
        res = replay_turn(
            obs,
            ReplayReader(),
            None,
            pcm=pcm,
            whisper_asr=asr,
            mode=mode,
            writer=writer,
        )
        assert res.audio_reached, f"Mode {mode} must feed synchronized PCM to audio branch"
        assert asr.calls >= 1, f"Mode {mode} must invoke FaintWhisperASR"
        assert res.notch_text == res.writer_text == "Open file now"
        assert res.traces, f"Mode {mode} must emit metadata traces"
        # Trace privacy: TraceEvent has no transcript, frame, audio, or window-title attributes.
        tr_fields = set(res.traces[0].__dataclass_fields__)
        assert not (tr_fields & {"text", "transcript", "crops", "pcm", "audio", "title"})

    # Verify focus change during slow final pass produces zero writes after disable.
    blocked_writer = RecordingWriter()
    blocked_writer.disable()
    res_blocked = replay_turn(obs, ReplayReader(), None, mode="desktop", writer=blocked_writer)
    assert res_blocked.notch_text == "Open file"
    assert res_blocked.writer_text == ""
    assert blocked_writer.writes == []

    # Verify edit_breakdown S/D/I accounting.
    bd = edit_breakdown("please open the file now", "please open file right now")
    assert bd.edits == 2
    assert bd.ref_words == 5
