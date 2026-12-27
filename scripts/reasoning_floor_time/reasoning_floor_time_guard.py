from __future__ import annotations

import fcntl
import json
import os
import resource
import signal
import sys
import time
import unittest
from datetime import UTC, datetime
from pathlib import Path

from guard_spoken_reasoning import environment
from reasoning_floor_guard import ROOT, preflight, pressure, swap, usage

HOME = ROOT / "out/reasoning_floor_time"
MIN_GIB = 7.3
MIN_SWAP = 900
CAP = 139


def run_stage(stage):
    if stage == "test":
        suite = unittest.defaultTestLoader.discover(
            "tests", "reasoning_floor_time*_test.py"
        )
        if (
            not suite.countTestCases()
            or not unittest.TextTestRunner().run(suite).wasSuccessful()
        ):
            raise SystemExit("Unit tests failed")
    elif stage == "inventory":
        from .reasoning_floor_time_data import inventory

        inventory()
    elif stage == "fit":
        from .reasoning_floor_time_fit import seal

        run_stage("test")
        seal()
    elif stage == "score":
        from .reasoning_floor_time_score import score

        score()
    else:
        raise SystemExit("Use inventory, test, fit or score")


def stop_reason(growth, peak, available, free, level, minimum=MIN_GIB, floor=MIN_SWAP):
    if level not in (1, 2):
        return "pressure"
    if growth >= 8:
        return "swap growth"
    if available < minimum or free < floor:
        return "insufficient headroom"
    if peak >= CAP:
        return "resident memory"
    return None


def guarded(stage):
    if sys.platform != "darwin" or ROOT != Path.cwd():
        raise SystemExit("Use the checkout on the local Mac")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    os.environ.update(
        environment() | {"CUDA_VISIBLE_DEVICES": "", "PYTORCH_ENABLE_MPS_FALLBACK": "0"}
    )
    HOME.mkdir(exist_ok=True, parents=True)
    minimum, floor, live = (
        (6.5, 930, 6.1) if stage in ("fit", "score") else (MIN_GIB, MIN_SWAP, MIN_GIB)
    )
    with (HOME / "serial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        earlier, before = preflight(minimum, floor)
        time.sleep(5)
        low, start = preflight(minimum, floor)
        if low > earlier or before["swapouts"] != start["swapouts"]:
            raise SystemExit("Swap changed during preflight")
        launched = time.monotonic()
        next_vm = launched + 0.5
        report = {
            "stage": stage,
            "guard_gib": minimum,
            "live_gib": live,
            "guard_free_mib": floor,
            "initial": start,
            "peak_mib": 0,
            "growth_mib": 0,
            "minimum_gib": start["available_gib"],
            "minimum_swap_mib": start["free_mib"],
            "max_pressure": start["pressure"],
            "ok": False,
        }

        def check(*_):
            nonlocal low, next_vm
            used, free = swap()
            low = min(used, low)
            state = usage(os.getpid())
            peak = max(
                state.resident_bytes,
                state.peak_physical_bytes,
                state.physical_bytes,
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            level = pressure()
            report["peak_mib"] = max(report["peak_mib"], peak / 2**20)
            report["growth_mib"] = max(report["growth_mib"], used - low)
            report["minimum_swap_mib"] = min(report["minimum_swap_mib"], free)
            report["max_pressure"] = max(report["max_pressure"], level)
            now = time.monotonic()
            if now > next_vm:
                next_vm = now + 0.5
                _, current = preflight(0, 0)
                report["minimum_gib"] = min(
                    report["minimum_gib"], current["available_gib"]
                )
            reason = stop_reason(
                used - low,
                report["peak_mib"],
                report["minimum_gib"],
                free,
                level,
                live,
                floor,
            )
            if reason or now - launched > 120:
                raise SystemExit("Local guard stopped the job on " + (reason or "time"))

        try:
            signal.signal(signal.SIGALRM, check)
            signal.setitimer(signal.ITIMER_REAL, 0.025, 0.025)
            check()
            run_stage(stage)
            check()
            report["ok"] = True
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            report["wall_s"] = round(time.monotonic() - launched, 4)
            report["end_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
            with (HOME / "guard.jsonl").open("a") as log:
                print(json.dumps(report), file=log)
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    guarded(*sys.argv[1:])
