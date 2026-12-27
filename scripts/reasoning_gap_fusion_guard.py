import argparse
import fcntl
import json
import os
import resource
import subprocess
import sys
import time
import unittest
from pathlib import Path

from reasoning_floor_guard import ROOT, environment, preflight, pressure, swap
from reasoning_gap_guard import check_status, memory, stamp, utc

CACHE = ROOT / "out/reasoning/gap_fusion"
CAP_MIB = 205
FLOOR_GB = 8.2
SWAP_MIB = 500


def state():
    used, data = preflight(FLOOR_GB * 1e9 / 2**30, SWAP_MIB)
    if data["pressure"] != 1:
        raise SystemExit(f"Deferred for pressure {data}")
    return used, data


def supervise(args):
    check_status()
    before, first = state()
    time.sleep(5)
    bottom, current = state()
    if bottom > before or current["swapouts"] != first["swapouts"]:
        raise SystemExit("Unstable swap during 5s preflight")
    if args.until - time.time() < 10:
        raise SystemExit("Slot expired before launch")
    report = {
        "stage": args.stage,
        "start_utc": stamp(),
        "initial": current,
        "max_pressure": 1,
        "peak_combined_mib": 0,
        "swap_growth_mib": 0,
        "min_available_gib": current["available_gib"],
        "min_free_mib": current["free_mib"],
    }
    started = last = time.monotonic()
    job = subprocess.Popen(
        [sys.executable, "-B", __file__, *sys.argv[1:]],
        stdin=subprocess.DEVNULL,
        env=environment()
        | {
            "FUSION_SUPERVISOR": str(os.getpid()),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join(
                [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT)]
            ),
            "CUDA_VISIBLE_DEVICES": "",
            "ARROW_IO_THREADS": "1",
        },
    )
    try:
        while job.poll() is None:
            try:
                rss = memory(os.getpid()) + memory(job.pid)
            except OSError:
                if job.poll() is not None:
                    break
                raise
            level, (used, free) = pressure(), swap()
            bottom = min(bottom, used)
            report["max_pressure"] = max(report["max_pressure"], level)
            report["peak_combined_mib"] = max(report["peak_combined_mib"], rss)
            report["swap_growth_mib"] = max(report["swap_growth_mib"], used - bottom)
            report["min_free_mib"] = min(report["min_free_mib"], free)
            if (
                rss >= CAP_MIB
                or used - bottom >= 8
                or level != 1
                or free < SWAP_MIB
                or time.time() >= args.until
            ):
                raise SystemExit("Memory, pressure or slot limit")
            if time.monotonic() - last >= 0.4:
                _, snapshot = state()
                report["min_available_gib"] = min(
                    report["min_available_gib"], snapshot["available_gib"]
                )
                last = time.monotonic()
            try:
                job.wait(timeout=0.02)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if job.poll() is None:
            job.kill()
            job.wait(timeout=3)
        report.update(
            end_utc=stamp(),
            elapsed_s=round(time.monotonic() - started, 6),
            child_peak_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            / 2**20,
            exit=job.returncode,
        )
        with (CACHE / "runs.jsonl").open("a") as log:
            print(json.dumps(report), file=log)
        print(json.dumps(report), flush=True)
    if job.returncode or report["child_peak_mib"] >= CAP_MIB:
        raise SystemExit("Unsuccessful guarded job")


def run(stage):
    from reasoning_gap_fusion_study import lock, score

    if stage == "score":
        score()
        return
    suite = unittest.defaultTestLoader.discover(
        "tests", "test_reasoning_gap_fusion*.py"
    )
    result = unittest.TextTestRunner().run(suite)
    if not result.testsRun or result.skipped or not result.wasSuccessful():
        raise SystemExit("Fusion tests failed")
    lock()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit_lock", "score"))
    parser.add_argument("--start", type=utc, required=True)
    parser.add_argument("--until", type=utc, required=True)
    args = parser.parse_args()
    if (
        sys.platform != "darwin"
        or Path.cwd() != ROOT
        or not args.start <= time.time() < args.until
    ):
        raise SystemExit("Use an approved local CPU window")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    if os.environ.get("FUSION_SUPERVISOR") == str(os.getppid()):
        run(args.stage)
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "serial.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(args)


if __name__ == "__main__":
    main()
