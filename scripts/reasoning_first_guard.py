from __future__ import annotations

import io
import json
import os
import signal
import sys
import time
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

from scripts.reasoning_direct_store import file_hash, require, save, timestamp
from scripts.reasoning_multicat_stage import Monitor, Stop

RUNS = {"red": ("21:03:00", "21:04:30", 30, 80), "green": ("21:24:00", "21:26:00", 45, 155)}
PRIVATE = ROOT / "out/reasoning/first_action"


def tests(report):
    runner = unittest.TextTestRunner(stream=io.StringIO())
    suite = unittest.defaultTestLoader.loadTestsFromName("test_reasoning_first_action")
    result = runner.run(suite)
    report.update(total=result.testsRun, failed=len(result.failures), errors=len(result.errors),
                  skipped=len(result.skipped), output=runner.stream.getvalue()[-2500:])
    return result.testsRun > 0 and result.wasSuccessful() and not result.skipped


def main(stage):
    os.umask(0o077)
    first, last, seconds, cap = RUNS[stage]
    start = time.monotonic()
    guard = Monitor(dict(stop_before_utc=f"2026-12-28T{last}Z", peak_mib_exclusive=cap,
                         launch_free_inactive_gib=8.5, live_free_inactive_gib=7, pressure=1))
    require(datetime.fromisoformat(f"2026-12-28T{first}Z").timestamp() <= time.time() < guard.stop, "slot")
    guard.stop = min(guard.stop, time.time() + seconds - 2)
    folder = PRIVATE / stage
    require(folder.resolve() == folder, "path")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = dict(started=timestamp(), stage=stage, guard=guard.log, passed=False)
    try:
        with guard:
            initial = guard.low
            since = time.monotonic()
            while time.monotonic() - since < 10:
                signal.pause()
                guard.check(launch=True)
                require(guard.low == initial, "unstable_swap")
            report["stable_seconds"] = round(time.monotonic() - since, 3)
            report["suite"] = file_hash(ROOT / "tests/test_reasoning_first_action.py")
            guard.check(launch=True)
            if stage == "green":
                sys.path.append(str(ROOT / ".venv/lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"))
            report["passed"] = tests(report)
    except (Stop, Exception) as exc:
        report.update(passed=False, failure=str(exc) if type(exc) in (Stop, ValueError) else type(exc).__name__)
    report.update(ended=timestamp(), elapsed_s=round(time.monotonic() - start, 4))
    save(folder / "receipt.json", report)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
