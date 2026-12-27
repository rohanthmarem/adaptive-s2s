import fcntl
import json
import os
import resource
import subprocess
import sys
import time
import unittest
from datetime import UTC, datetime
from pathlib import Path

from reasoning_floor_guard import ROOT, environment, preflight, pressure, swap, usage

CACHE = ROOT / "out/reasoning_uptake"
FLOOR_GIB = 7.0
FREE_MIB = 900
STOP_MIB = 290
STAGES = ("schema", "inventory", "test", "fit", "score", "verify")


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def run(stage):
    if stage == "test":
        suite = unittest.defaultTestLoader.discover(
            "tests", "test_reasoning_uptake*.py"
        )
        result = unittest.TextTestRunner().run(suite)
        if not result.testsRun or result.skipped or not result.wasSuccessful():
            raise SystemExit("Uptake checks failed")
    elif stage in ("schema", "inventory"):
        from reasoning_uptake_data import inspect

        inspect(stage)
    else:
        from reasoning_uptake_study import study

        study(stage)


def resident(pid):
    r = usage(pid)
    return max(r.resident_bytes, r.peak_physical_bytes, r.physical_bytes) / 2**20


def status():
    result = subprocess.check_output(
        ["colab-pool", "status"], text=True, stdin=subprocess.DEVNULL, timeout=20
    )
    for line in result.splitlines():
        if line.lstrip().startswith(("Memory:", "mac ", "vm ")):
            print("|".join(line.split("|")[:2]), flush=True)


def supervise(stage):
    status()
    first, before = preflight(FLOOR_GIB, FREE_MIB)
    time.sleep(5)
    low, initial = preflight(FLOOR_GIB, FREE_MIB)
    if low > first or before["swapouts"] != initial["swapouts"]:
        raise SystemExit("Unstable swap during preflight")
    launch = last = time.monotonic()
    audit = {
        "stage": stage,
        "start_utc": now(),
        "initial": initial,
        "combined_peak_mib": 0,
        "swap_growth_mib": 0,
        "max_pressure": initial["pressure"],
        "min_available_gib": initial["available_gib"],
        "min_free_mib": initial["free_mib"],
    }
    job = subprocess.Popen(
        [sys.executable, __file__, stage],
        stdin=subprocess.DEVNULL,
        env=environment()
        | {"UPTAKE_PARENT": str(os.getpid()), "CUDA_VISIBLE_DEVICES": ""},
    )
    try:
        while job.poll() is None:
            try:
                rss = resident(os.getpid()) + resident(job.pid)
            except OSError:
                if job.poll() is not None:
                    break
                raise
            used, free = swap()
            low = min(low, used)
            level = pressure()
            audit["combined_peak_mib"] = max(audit["combined_peak_mib"], rss)
            audit["swap_growth_mib"] = max(audit["swap_growth_mib"], used - low)
            audit["max_pressure"] = max(audit["max_pressure"], level)
            audit["min_free_mib"] = min(audit["min_free_mib"], free)
            t = time.monotonic()
            if (
                level not in (1, 2)
                or used - low >= 8
                or free < FREE_MIB
                or rss >= STOP_MIB
                or t - launch > 120
            ):
                raise SystemExit("Stopped for memory pressure, swap, RSS or time")
            if t - last > 0.7:
                _, point = preflight(FLOOR_GIB, FREE_MIB)
                audit["min_available_gib"] = min(
                    audit["min_available_gib"], point["available_gib"]
                )
                last = t
            time.sleep(0.01)
    finally:
        if job.poll() is None:
            job.kill()
            job.wait(timeout=3)
        audit.update(
            end_utc=now(),
            elapsed_s=round(time.monotonic() - launch, 5),
            child_maxrss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            / 2**20,
            exit=job.returncode,
        )
        with (CACHE / "runs.jsonl").open("a") as out:
            print(json.dumps(audit), file=out)
        print(json.dumps(audit), flush=True)
    if job.returncode or audit["child_maxrss_mib"] >= 320:
        raise SystemExit("Unsuccessful guarded run")


def main(stage):
    if sys.platform != "darwin" or Path.cwd() != ROOT or stage not in STAGES:
        raise SystemExit("Run from local Mac repository using a supported stage")
    if os.environ.get("UPTAKE_PARENT") == str(os.getppid()):
        run(stage)
        return
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    CACHE.mkdir(exist_ok=True, parents=True)
    with (CACHE / "serial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(stage)


if __name__ == "__main__":
    main(*sys.argv[1:])
