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

CACHE = ROOT / "out/reasoning/gap_smart_ami"
PLAN = ROOT / "experiments/reasoning/gap_smart_ami_plan.json"
LIMITS = json.loads(PLAN.read_bytes())["guard"]


def state():
    used, info = preflight(
        LIMITS["available_gb"] * 1e9 / 2**30, LIMITS["free_swap_mib"]
    )
    if info["pressure"] != LIMITS["pressure"]:
        raise SystemExit(f"Deferred {info}")
    return used, info


def monitor(args):
    check_status()
    initial, first = state()
    time.sleep(LIMITS["stable_seconds"])
    low, before = state()
    if low > initial or before["swapouts"] != first["swapouts"]:
        raise SystemExit("Preflight swap changed")
    if args.until - time.time() < 15:
        raise SystemExit("Not enough headroom in the CPU slot")
    report = {
        "stage": args.stage,
        "start_utc": stamp(),
        "initial": before,
        "min_available_gib": before["available_gib"],
        "min_free_mib": before["free_mib"],
        "swap_growth_mib": 0,
        "peak_combined_mib": 0,
        "max_pressure": before["pressure"],
        "cap_mib": LIMITS["rss_mib"],
    }
    started = previous = time.monotonic()
    job = subprocess.Popen(
        [sys.executable, "-B", __file__, *sys.argv[1:]],
        stdin=subprocess.DEVNULL,
        env=environment()
        | {
            "SMART_AMI_SUPERVISOR": str(os.getpid()),
            "PYTHONPATH": os.pathsep.join(
                [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT)]
            ),
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTORCH_ENABLE_MPS_FALLBACK": "0",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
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
            low = min(low, used)
            report["peak_combined_mib"] = max(report["peak_combined_mib"], rss)
            report["swap_growth_mib"] = max(report["swap_growth_mib"], used - low)
            report["min_free_mib"] = min(report["min_free_mib"], free)
            report["max_pressure"] = max(report["max_pressure"], level)
            if (
                rss >= report["cap_mib"]
                or level != LIMITS["pressure"]
                or free < LIMITS["free_swap_mib"]
                or used - low >= LIMITS["swap_growth_stop_mib"]
                or time.time() >= args.until
            ):
                raise SystemExit("Stopped for RAM, pressure, swap, or CPU slot")
            if time.monotonic() - previous >= 0.5:
                _, snapshot = state()
                report["min_available_gib"] = min(
                    report["min_available_gib"], snapshot["available_gib"]
                )
                previous = time.monotonic()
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
    if job.returncode or report["child_peak_mib"] >= report["cap_mib"]:
        raise SystemExit("Guarded AMI stage incomplete")


def work(args):
    if args.stage == "watchdog":
        from reasoning_gap_watchdog import audit

        audit()
        return
    if args.stage == "score":
        from reasoning_gap_smart_ami_score import score

        score()
        return
    tests = unittest.defaultTestLoader.discover("tests", "test_reasoning_gap_smart*.py")
    result = unittest.TextTestRunner().run(tests)
    if not result.testsRun or result.skipped or not result.wasSuccessful():
        raise SystemExit("Failed synthetic clock tests")
    from reasoning_gap_smart_ami import forecast

    if not forecast(args.until - 2):
        raise SystemExit("Checkpointed for resume")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("predict", "score", "watchdog"))
    parser.add_argument("--start", type=utc, required=True)
    parser.add_argument("--until", type=utc, required=True)
    args = parser.parse_args()
    if (
        sys.platform != "darwin"
        or Path.cwd() != ROOT
        or not args.start <= time.time() < args.until
    ):
        raise SystemExit("Use a cleared local CPU window")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    if os.environ.get("SMART_AMI_SUPERVISOR") == str(os.getppid()):
        work(args)
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "serial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor(args)


if __name__ == "__main__":
    main()
