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
