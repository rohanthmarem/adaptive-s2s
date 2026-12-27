from __future__ import annotations

import runpy
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))

from decode_live_asr_gamma.cpu.replication import study as r
from spoken_reasoning import write_json


def test_original_registration_remains_inspectable_after_new_slot():
    old = r.d.ROOT, r.d.START, r.d.END, r.d.RESULT, r.initial.SPEC, r.initial.policy.LIMITS
    with r.replication():
        assert r.d.START == r.START and r.d.END == r.END
        assert r.d.ROOT == r.ROOT and r.d.RESULT.parent == r.ROOT
        assert r.initial.SPEC["add"]["file_backed_gib"] == 4.0
        assert r.initial.policy.LIMITS["available_gib"] == 10.6
    assert old == (r.d.ROOT, r.d.START, r.d.END, r.d.RESULT, r.initial.SPEC, r.initial.policy.LIMITS)


def test_running_limits_and_each_launch_are_distinct(monkeypatch):
    prior = r.initial
    monkeypatch.setattr(
        prior.policy.first, "slot_end", lambda: prior.datetime.now(prior.UTC) + timedelta(seconds=500)
    )
    monkeypatch.setattr(prior, "reference", lambda: (5.3, 301))
    state = [5.3, 301]
    monkeypatch.setattr(prior, "counters", lambda _: tuple(state))
    with r.replication():
        probe = r.Guard()
        probe.slot.sample = lambda: SimpleNamespace(available=10.6, pressure=1, used=980, free=662)
        probe.require()
        probe.ready = True
        state[0] = 4.0
        assert probe.observe() is None
        with pytest.raises(SystemExit, match="launch"):
            probe.require()
        state[0] = 5.4
        probe.require()
        assert probe.record()["launch_file_backed_gib"] == 5.4
        state[1] += 1
        assert probe.observe() == "swapouts"
        state[:] = [3.99, 301]
        assert probe.observe() == "file_backed"


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    pilot = runpy.run_path(str(Path(__file__).resolve().parents[1] / "test_pilot.py"))
    guard = pilot["study"].__wrapped__(tmp_path, monkeypatch)
    simulate = r.run.supervise.side_effect
    ids = iter(range(9))

    def record():
        i = next(ids)
        return {
            "observed": (r.START + timedelta(seconds=9 + i * 2)).isoformat(),
            "samples": 11 + i * 50,
            "launch_file_backed_gib": 5.3,
            "min_file_backed_gib": 4.1 if i else 5.3,
            "pressure": 1,
            "available_gib": 11,
            "free_mib": 700,
            "growth_mib": 1 if i else 0,
            "initial_swapouts": 43,
            "swapouts": 43,
            "stable_s": 8.1,
        }

    guard.record = record

    def simulate_worker(block, arm, probe, path):
        return simulate(block, arm, path, probe) | {
            "min_available_gib": 11,
            "min_swap_free_mib": 700,
            "swap_growth_mib": 1,
            "resource": probe.record(),
        }

    monkeypatch.setattr(r, "supervise", Mock(side_effect=simulate_worker))
    monkeypatch.setattr(r, "Guard", lambda: guard)
    monkeypatch.setattr(r, "authorize", Mock())
    monkeypatch.setattr(r, "ROOT", tmp_path / "replica")
    monkeypatch.setattr(r, "PREFLIGHT", r.ROOT / "preflight.json")
    monkeypatch.setattr(r, "FAILURE", r.ROOT / "failure.json")
    monkeypatch.setattr(r, "SEAL", r.ROOT / "sealed.json")
    write_json(r.SEAL, {"test": True})
    with r.replication():
        yield guard


def test_full_replication_reorders_neither_workers_nor_saved_interruption(synthetic):
    r.execute()
    r.execute()
    assert r.supervise.call_count == 8
    synthetic.start.assert_called_once()
    summary = r.collect()
    assert [(x["block"], x["arm"]) for x in summary["runs"]] == r.d.cases()
    assert summary["interruption"] == r.panel.read(r.ABORT)
    assert summary["first_observations"] == r.panel.read(r.initial.JOURNAL)
    assert summary["exposure"] == r.SPEC["exposure"]
    assert all(not x["pass"] for x in summary["gates"].values())
    record = r.panel.read(r.d.path(1, "defer"))
    record["guard"]["resource"]["launch_file_backed_gib"] = 5.299
    write_json(r.d.path(1, "defer"), record)
    with pytest.raises(ValueError, match="launch"):
        r.collect()


def test_second_interruption_can_never_be_replayed(synthetic):
    r.supervise.side_effect = None
    r.supervise.return_value = {"stop": "swapouts", "status": -9}
    with pytest.raises(SystemExit, match="interrupted"):
        r.execute()
    with pytest.raises(SystemExit, match="rerun"):
        r.execute()
    assert r.supervise.call_count == 1 and not r.d.RESULT.exists()
    assert r.panel.read(r.FAILURE)["completed"] == []


def test_preflight_failure_records_no_payload(synthetic):
    synthetic.start.side_effect = SystemExit("file_backed")
    with pytest.raises(SystemExit, match="file_backed"):
        r.execute()
    r.supervise.assert_not_called()
    assert not r.PREFLIGHT.exists()
    assert r.panel.read(r.FAILURE)["reason"] == "file_backed"
    with pytest.raises(SystemExit, match="rerun"):
        r.execute()
