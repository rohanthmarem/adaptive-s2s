from __future__ import annotations

from threading import Event, Thread
from time import monotonic

import pytest
from decode_live_asr_gamma.efficient import design, replication
from decode_live_asr_gamma.efficient.thread_count import threads


def test_counter_follows_a_worker_without_forking(monkeypatch):
    monkeypatch.setattr("subprocess.Popen", lambda *a, **kw: pytest.fail("Unexpected thread probe process"))
    ready = Event()
    finish = Event()

    def worker():
        ready.set()
        finish.wait(2)

    start = threads()
    other = Thread(target=worker)
    other.start()
    try:
        assert ready.wait(1)
        assert threads() == start + 1
    finally:
        finish.set()
        other.join()
    deadline = monotonic() + 0.5
    while threads() != start and monotonic() < deadline:
        Event().wait(0.002)
    assert threads() == start


def test_separate_registered_trial():
    plan = replication.confirm()
    assert plan["order"] == design.DESIGN["order"]
    assert plan["guard"] == design.GUARD
    assert replication.SEAL != design.SEAL and replication.RESULT != design.RESULT
    for case in design.cases():
        assert replication.batch(*case) != design.batch(*case)
    assert not (design.ROOT / "batches/0_pack.worker.json").exists()
