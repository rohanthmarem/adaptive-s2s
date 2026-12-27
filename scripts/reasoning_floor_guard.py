import fcntl
import json
import os
import re
import resource
import signal
import subprocess
import sys
import time
import unittest
from datetime import UTC, datetime
from pathlib import Path

from guard_spoken_reasoning import environment, pressure, usage
from synthesis_focus_guard import swap

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "out/reasoning_floor"


def preflight(minimum, free_limit):
    data = subprocess.check_output(
        ["vm_stat"], text=True, timeout=3, stdin=subprocess.DEVNULL
    )
    size = int(re.search(r"page size of (\d+) bytes", data)[1])
    rows = {k: int(v) for k, v in re.findall(r"^(.+?):\s+(\d+)\.", data, re.MULTILINE)}
    count = sum(
        rows[k]
        for k in (
            "Pages free",
            "Pages inactive",
            "Pages speculative",
            "Pages purgeable",
        )
    )
    used, free = swap()
    level = pressure()
    values = {
        "available_gib": count * size / 2**30,
        "free_mib": free,
        "pressure": level,
        "swapouts": rows["Swapouts"],
    }
    if level not in (1, 2) or count * size < minimum * 2**30 or free < free_limit:
        raise SystemExit(f"Deferred {values}")
    return used, values


def dispatch(stage):
    if stage == "test":
        suite = unittest.defaultTestLoader.discover("tests", "test_reasoning_floor*.py")
        if (
            not suite.countTestCases()
            or not unittest.TextTestRunner().run(suite).wasSuccessful()
        ):
            raise SystemExit("Unit tests failed")
    elif stage in ("index", "inventory"):
        from reasoning_floor_data import run

        run(stage)
    else:
        from benchmark_reasoning_floor import run

        run(stage)


def run(stage):
    if stage not in ("test", "index", "inventory", "fit", "score"):
        raise SystemExit("Unknown stage")
    if sys.platform != "darwin" or Path.cwd() != ROOT:
        raise SystemExit("Use the repository on the local Mac")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    os.environ.update(
        environment() | {"CUDA_VISIBLE_DEVICES": "", "PYTORCH_ENABLE_MPS_FALLBACK": "0"}
    )
    minimum, floor, cap = (7, 535, 139) if stage in ("fit", "score") else (6, 480, 90)
    CACHE.mkdir(exist_ok=True, parents=True)
    with (CACHE / "job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old, before = preflight(minimum, floor)
        time.sleep(5)
        start, after = preflight(minimum, floor)
        if start > old or before["swapouts"] != after["swapouts"]:
            raise SystemExit("Unstable swap during preflight")
        report = {
            "stage": stage,
            "initial": after,
            "limit_mib": cap,
            "peak_mib": 0,
            "growth_mib": 0,
            "pressure": 0,
            "ok": False,
        }
        launched = time.monotonic()
        low = start

        def check(*_):
            nonlocal low
            state = usage(os.getpid())
            high = max(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                state.resident_bytes,
                state.peak_physical_bytes,
                state.physical_bytes,
            )
            current, free = swap()
            low = min(low, current)
            level = pressure()
            report["growth_mib"] = max(report["growth_mib"], current - low)
            report["peak_mib"] = max(report["peak_mib"], high / 2**20)
            report["pressure"] = max(level, report["pressure"])
            if (
                level not in (1, 2)
                or current > low
                or free < floor
                or high >= cap * 2**20
                or time.monotonic() - launched > 114
            ):
                raise SystemExit("Stopped at local resource guard")

        try:
            signal.signal(signal.SIGALRM, check)
            signal.setitimer(signal.ITIMER_REAL, 0.025, 0.025)
            check()
            dispatch(stage)
            check()
            report["ok"] = True
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            report["wall_s"] = round(time.monotonic() - launched, 4)
            report["end_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
            with (CACHE / "guard.jsonl").open("a") as out:
                print(json.dumps(report), file=out)
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
