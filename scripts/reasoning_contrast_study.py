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

from reasoning_floor_guard import ROOT, environment, preflight, pressure, swap, usage

from scripts.reasoning_contrast_source import CACHE


def dispatch(stage):
    if stage == "test":
        cases = unittest.defaultTestLoader.discover(
            "tests", "reasoning_contrast*_test.py"
        )
        if (
            not cases.countTestCases()
            or not unittest.TextTestRunner().run(cases).wasSuccessful()
        ):
            raise SystemExit("Contrast checks failed")
    elif stage == "clock":
        from scripts.reasoning_contrast_clock import audit

        audit()
    elif stage == "lock":
        from scripts.reasoning_contrast_score import seal

        seal()
    elif stage == "score":
        from scripts.reasoning_contrast_metrics import evaluate

        evaluate()
    else:
        raise ValueError("Use test, clock, lock or score")


def run(stage):
    if ROOT != Path.cwd() or sys.platform != "darwin":
        raise SystemExit("Run in this checkout on macOS")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    os.environ.update(
        environment() | {"CUDA_VISIBLE_DEVICES": "", "PYTORCH_ENABLE_MPS_FALLBACK": "0"}
    )
    CACHE.mkdir(exist_ok=True, parents=True)
    with (CACHE / "serial.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old, first = preflight(6.3, 535)
        time.sleep(5)
        low, start = preflight(6.3, 535)
        available = min(first["available_gib"], start["available_gib"])
        free_at_start = min(first["free_mib"], start["free_mib"])
        if available >= 7:
            floor, cap = 535, 145
        elif available >= 6.5 and free_at_start >= 930:
            floor, cap = 930, 145
        else:
            floor, cap = 750, 100
        if low > old or first["swapouts"] != start["swapouts"] or free_at_start < floor:
            raise SystemExit(f"Deferred under swap guard {start}")
        report = {
            "stage": stage,
            "cap_mib": cap,
            "initial": start,
            "minimum_swap_mib": start["free_mib"],
            "peak_mib": 0.0,
            "growth_mib": 0.0,
            "maximum_pressure": start["pressure"],
            "minimum_gib": start["available_gib"],
            "ok": False,
        }
        begin = time.monotonic()
        next_vm = begin + 0.5

        def check(*_, final=False):
            nonlocal low, next_vm
            used, free = swap()
            low = min(low, used)
            state = usage(os.getpid())
            high = (
                max(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    state.resident_bytes,
                    state.peak_physical_bytes,
                    state.physical_bytes,
                )
                / 2**20
            )
            report["peak_mib"] = max(high, report["peak_mib"])
            report["minimum_swap_mib"] = min(free, report["minimum_swap_mib"])
            report["growth_mib"] = max(report["growth_mib"], used - low)
            level = pressure()
            report["maximum_pressure"] = max(report["maximum_pressure"], level)
            if (
                level not in (1, 2)
                or used > low
                or free < floor
                or high >= cap
                or time.monotonic() - begin > 100
            ):
                raise SystemExit("Resource guard stopped study")
            if final or time.monotonic() >= next_vm:
                next_vm = time.monotonic() + 0.5
                _, state = preflight(6.1, floor)
                report["minimum_gib"] = min(
                    report["minimum_gib"], state["available_gib"]
                )
                if state["swapouts"] != start["swapouts"]:
                    raise SystemExit("New swapouts")

        try:
            signal.signal(signal.SIGALRM, check)
            signal.setitimer(signal.ITIMER_REAL, 0.04, 0.04)
            check()
            dispatch(stage)
            signal.setitimer(signal.ITIMER_REAL, 0)
            check(final=True)
            report["ok"] = True
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            report["end_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
            report["wall_s"] = round(time.monotonic() - begin, 4)
            with (CACHE / "guard.jsonl").open("a") as log:
                print(json.dumps(report), file=log)
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
