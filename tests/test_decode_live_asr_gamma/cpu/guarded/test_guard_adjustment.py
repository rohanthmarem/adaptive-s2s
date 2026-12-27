from __future__ import annotations

import resource
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))

from decode_live_asr_gamma.cpu.guarded import run as guard


def test_mach_counters_distinguish_anonymous_and_external_pages():
    sample = SimpleNamespace(
        remaining=[0, 0, 57, 113, 19, (91 << 32) | (7 * 2**30 // resource.getpagesize())]
    )
    assert guard.counters(sample) == (7, 113)


def test_adjustment_is_local_and_all_original_caps_still_bind():
    old = guard.policy.LIMITS
    with guard.adjusted():
        assert guard.policy.LIMITS == old | {"available_gib": 10.6, "swap_free_mib": 660, "stable_s": 8}
        assert guard.policy.stop_reason(10.6, 1, 660, 8, 2016 * 2**20 - 1, 3) is None
        assert guard.policy.stop_reason(10.59, 1, 660, 8, 0, 3) == "headroom"
        assert guard.policy.stop_reason(10.6, 1, 659.99, 8, 0, 3) == "headroom"
        assert guard.policy.stop_reason(10.6, 1, 660, 8.01, 0, 3) == "swap_growth"
        assert guard.policy.stop_reason(10.6, 2, 660, 8, 0, 3) == "pressure"
        assert guard.policy.stop_reason(10.6, 1, 660, 8, 2016 * 2**20, 3) == "memory_cap"
        assert guard.policy.stop_reason(10.6, 1, 660, 8, 0, 2.9) == "deadline"
    assert old is guard.policy.LIMITS and old["swap_free_mib"] == 800


def test_extra_guard_enforces_file_backing_and_zero_new_swapouts():
    assert guard.additional_stop(6, 0, 0, True) is None
    assert guard.additional_stop(6, 0, 0.01, True) == "unstable_swap"
    assert guard.additional_stop(5.999, 0, 0, False) == "file_backed"
    assert guard.additional_stop(6, 1, 0, False) == "swapouts"
    assert guard.additional_stop(6, -1, 0, False) == "swapouts"
    assert guard.additional_stop(6, 0, 8, False) is None


def test_serial_evidence_keeps_preflight_and_rejects_new_swapouts(tmp_path, monkeypatch):
    monkeypatch.setattr(guard.d, "ROOT", tmp_path)
    records = []
    for i, case in enumerate([None, *guard.d.cases()]):
        if case:
            path = guard.d.path(*case)
            guard.write_json(path, {"case": case})
        records.append(
            {
                "observed": (guard.d.START + timedelta(seconds=10 + i)).isoformat(),
                "samples": 10 + i,
                "available_gib": 10.6,
                "min_file_backed_gib": 6.0,
                "growth_mib": 8 if i else 0,
                "pressure": 1,
                "initial_swapouts": 119,
                "swapouts": 119,
                "stable_s": 8.1,
                "free_mib": 660,
                "batch": guard.digest(path) if case else None,
            }
        )
    guard.validate(records)
    with pytest.raises(ValueError):
        guard.validate(records[:-1])
    for index, key, value in [
        (0, "growth_mib", 0.1),
        (2, "min_file_backed_gib", 5.99),
        (5, "swapouts", 120),
        (6, "free_mib", 657),
        (4, "batch", None),
        (1, "available_gib", 10.5999),
        (7, "stable_s", 7.9),
    ]:
        old = records[index][key]
        records[index][key] = value
        with pytest.raises(ValueError, match="guard"):
            guard.validate(records)
        records[index][key] = old


def test_new_swapout_reaches_existing_process_supervisor(monkeypatch):
    monkeypatch.setattr(
        guard.policy.first, "slot_end", lambda: guard.datetime.now(guard.UTC) + timedelta(seconds=90)
    )
    monkeypatch.setattr(guard, "reference", lambda: (6.5, 121))
    readings = iter([(6.5, 121), (6.2, 121), (6.1, 122)])
    monkeypatch.setattr(guard, "counters", lambda _: next(readings))
    with guard.adjusted():
        probe = guard.Guard()
        probe.slot.sample = lambda: SimpleNamespace(available=11, pressure=1, free=667, used=895)
        assert probe.observe() is None
        probe.ready = True
        assert probe.observe() is None
        assert probe.observe() == "swapouts"
        assert probe.record()["swapouts"] == 122
        assert probe.record()["min_file_backed_gib"] == 6.1
