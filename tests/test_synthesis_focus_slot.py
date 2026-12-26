import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import synthesis_focus_guard as guard
import synthesis_focus_slot as slot


def sample(t, used=4000, available=7.3, free=1000, level=2):
    return slot.Sample(t, available, level, used, free)


@pytest.mark.parametrize("change", [
    {"available": 7.1999}, {"free": 999.9}, {"used": 4000.1}, {"level": 4},
])
def test_slot_requires_a_complete_window_after_an_unsafe_reading(change):
    stable = slot.Stability()
    assert not stable.ready(sample(0))
    assert not stable.ready(sample(9.9))
    assert not stable.ready(sample(10, **change))
    assert not stable.ready(sample(11))
    assert not stable.ready(sample(19.9))
    assert stable.ready(sample(21))


def test_slot_permits_decreasing_swap_and_checks_headroom_until_exit(monkeypatch):
    stable = slot.Stability()
    assert not stable.ready(sample(0))
    assert not stable.ready(sample(5, used=3800))
    assert stable.ready(sample(10, used=3790))
    assert sample(0, available=7.2).safe()
    readings = iter([8.0, 6.7, 6.6999, 7.9])
    monkeypatch.setattr(slot, "MacMemory", lambda: SimpleNamespace(available=lambda: next(readings)))
    monitor = slot.Slot()
    assert monitor.check(1500) is None
    assert monitor.check(900) is None
    assert monitor.check(1050) == "available_memory"
    assert monitor.check(899) == "free_swap"
    assert (monitor.minimum_gb, monitor.minimum_swap_mib) == (6.6999, 899)


@pytest.mark.parametrize(("level", "available", "used", "free", "peak", "stop"), [
    (1, 7.4, 3916, 1000, 754, None),
    (1, 7.4, 3917, 1000, 500, "swap"),
    (2, 6.7, 3916, 900, 616, None),
    (1, 7.4, 3900, 899, 500, "free_swap"),
    (1, 6.6999, 3900, 1050, 500, "available_memory"),
    (2, 7.4, 3900, 1050, 755, "memory"),
    (4, 7.4, 3900, 1050, 500, "pressure"),
])
def test_native_guard_kills_a_running_job_on_new_pressure(monkeypatch, tmp_path, level, available, used, free, peak, stop):
    class Process:
        pid = 1234
        returncode = None
        polls = 0

        def poll(self):
            self.polls += 1
            if self.polls >= 3 and not stop and self.returncode is None:
                self.returncode = 0
            return self.returncode

        def wait(self, timeout):
            if self.returncode is None:
                raise guard.subprocess.TimeoutExpired("test", timeout)
            return self.returncode

        def kill(self):
            self.returncode = -9

    proc = Process()
    samples = iter([(3900, 1100), (used, free), (used, free)])
    readings = iter([8.0, available, available])
    pressures = iter([1, level, level])
    rss = iter([100, peak])
    monkeypatch.setattr(slot, "MacMemory", lambda: SimpleNamespace(available=lambda: next(readings)))
    monkeypatch.setattr(slot.Slot, "start", lambda self: (4000, 8.0, 755))
    monkeypatch.setattr(guard, "swap", lambda: next(samples))
    monkeypatch.setattr(guard, "pressure", lambda: next(pressures))
    monkeypatch.setattr(guard, "OUT", tmp_path)
    monkeypatch.setattr(guard, "usage", lambda pid: SimpleNamespace(
        resident_bytes=next(rss) * 2**20, physical_bytes=0, peak_physical_bytes=0,
    ))
    monkeypatch.setattr(guard.subprocess, "Popen", lambda *a, **kw: proc)
    monkeypatch.setattr(guard.resource, "getrusage", lambda kind: SimpleNamespace(ru_maxrss=0))
    if stop:
        with pytest.raises(SystemExit):
            guard.supervise("native-render", [], True)
    else:
        guard.supervise("native-render", [], True)
    record = json.loads((tmp_path / "guard.jsonl").read_text())
    assert record["stop"] == stop and record["minimum_available_gb"] == available
    assert record["status"] == (-9 if stop else 0)
