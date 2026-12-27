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
from reasoning_gap_guard import memory, stamp, utc

DIR = ROOT / "out/reasoning/gap_rearm"
PLAN = ROOT / "experiments/reasoning/gap_rearm_plan.json"
LIMIT = json.loads(PLAN.read_bytes())["guard"]


def snapshot():
    used, state = preflight(
        LIMIT["minimum_available_gb"] * 1e9 / 2**30, LIMIT["minimum_swap_free_mib"]
    )
    if state["pressure"] != LIMIT["pressure"]:
        raise SystemExit(f"Deferred {state}")
    return used, state


def work(stage):
    if stage in ("check", "lock"):
        tests = unittest.defaultTestLoader.discover(
            "tests", "test_reasoning_gap_rearm.py"
        )
        result = unittest.TextTestRunner().run(tests)
        if not result.wasSuccessful() or not result.testsRun or result.skipped:
            raise SystemExit("Failed controller tests")
    if stage == "lock":
        from reasoning_gap_rearm_data import seal

        seal()
    elif stage == "score":
        from reasoning_gap_rearm_score import score

        score()
    if {"numpy", "torch", "pyarrow", "onnxruntime"} & sys.modules.keys():
        raise SystemExit("Unexpected dependency")


def monitor(args):
    initial, first = snapshot()
    time.sleep(LIMIT["stable_seconds"])
    low, ready = snapshot()
    if low > initial or first["swapouts"] != ready["swapouts"]:
        raise SystemExit("Swap unstable")
    if args.until - time.time() < 8:
        raise SystemExit("Insufficient CPU budget")
    info = {
        "stage": args.stage,
        "started_utc": stamp(),
        "min_available_gib": ready["available_gib"],
        "min_swap_free_mib": ready["free_mib"],
        "peak_combined_mib": 0,
        "peak_growth_mib": 0,
        "max_pressure": ready["pressure"],
    }
    started = previous = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-B", "-S", __file__, *sys.argv[1:]],
        stdin=subprocess.DEVNULL,
        env=environment()
        | {
            "GAP_REARM_PARENT": str(os.getpid()),
            "PYTHONPATH": os.pathsep.join([str(ROOT / "scripts"), str(ROOT / "src")]),
        },
    )
    try:
        while proc.poll() is None:
            try:
                rss = memory(os.getpid()) + memory(proc.pid)
            except OSError:
                if proc.poll() is not None:
                    break
                raise
            level, (used, free) = pressure(), swap()
            low = min(low, used)
            info["peak_combined_mib"] = max(info["peak_combined_mib"], rss)
            info["peak_growth_mib"] = max(info["peak_growth_mib"], used - low)
            info["min_swap_free_mib"] = min(info["min_swap_free_mib"], free)
            info["max_pressure"] = max(info["max_pressure"], level)
            if (
                level != LIMIT["pressure"]
                or used - low >= LIMIT["max_swap_growth_mib"]
                or free < LIMIT["minimum_swap_free_mib"]
                or rss >= LIMIT["max_combined_mib"]
                or time.time() >= args.until
            ):
                raise SystemExit("Pressure, memory or time stop")
            if time.monotonic() - previous >= 0.5:
                _, now = snapshot()
                info["min_available_gib"] = min(
                    info["min_available_gib"], now["available_gib"]
                )
                previous = time.monotonic()
            try:
                proc.wait(timeout=0.03)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
        info.update(
            elapsed_s=round(time.monotonic() - started, 6),
            finished_utc=stamp(),
            child_peak_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            / 2**20,
            exit=proc.returncode,
        )
        with (DIR / "runs.jsonl").open("a") as log:
            print(json.dumps(info), file=log)
        print(json.dumps(info), flush=True)
    if proc.returncode or info["child_peak_mib"] >= LIMIT["max_combined_mib"]:
        raise SystemExit("Guarded study incomplete")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("check", "lock", "score"))
    parser.add_argument("--start", type=utc, required=True)
    parser.add_argument("--until", type=utc, required=True)
    parser.add_argument("--swap-free", type=int, choices=(700, 800), default=800)
    args = parser.parse_args()
    LIMIT["minimum_swap_free_mib"] = args.swap_free
    if (
        sys.platform != "darwin"
        or not sys.flags.no_site
        or Path.cwd() != ROOT
        or not args.start <= time.time() < args.until
    ):
        raise SystemExit("Use local Python -S in an approved window")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    if os.environ.get("GAP_REARM_PARENT") == str(os.getppid()):
        work(args.stage)
        return
    DIR.mkdir(parents=True, exist_ok=True)
    with (DIR / "serial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor(args)


if __name__ == "__main__":
    main()
