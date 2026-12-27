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
from reasoning_gap_external_data import CACHE
from reasoning_gap_guard import check_status, memory, stamp, utc

STAGES = ("prepare", "test", "pilot_gate", "pilot_smart", "gate", "smart", "score")
FLOOR = 6.5
FREE = 500


def run(stage, until):
    if stage == "prepare":
        from reasoning_gap_external_data import prepare

        prepare()
    elif stage == "test":
        suite = unittest.defaultTestLoader.discover(
            "tests", "test_reasoning_gap_external*.py"
        )
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.testsRun or result.skipped or not result.wasSuccessful():
            raise SystemExit("Incomplete external tests")
    elif stage == "score":
        from reasoning_gap_external_score import score

        score()
    else:
        from reasoning_gap_external_run import replay

        replay(stage.removeprefix("pilot_"), stage.startswith("pilot_"), until - 6)


def supervise(args):
    check_status()
    first, before = preflight(FLOOR, FREE)
    time.sleep(5)
    low, state = preflight(FLOOR, FREE)
    if low > first or state["swapouts"] != before["swapouts"]:
        raise SystemExit("Swap unstable over five seconds")
    if args.until - time.time() < 13:
        raise SystemExit("Slot expired before launch")
    report = {
        "stage": args.stage,
        "initial": state,
        "cap_mib": args.cap,
        "start_utc": stamp(),
        "peak_combined_mib": 0,
        "swap_growth_mib": 0,
        "max_pressure": state["pressure"],
        "min_available_gib": state["available_gib"],
        "min_free_mib": state["free_mib"],
    }
    started = last = time.monotonic()
    job = subprocess.Popen(
        [sys.executable, "-B", __file__, *sys.argv[1:]],
        stdin=subprocess.DEVNULL,
        env=environment()
        | {
            "EXTERNAL_SUPERVISOR": str(os.getpid()),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join(
                [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT)]
            ),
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
            report["max_pressure"] = max(report["max_pressure"], level)
            report["peak_combined_mib"] = max(report["peak_combined_mib"], rss)
            report["swap_growth_mib"] = max(report["swap_growth_mib"], used - low)
            report["min_free_mib"] = min(report["min_free_mib"], free)
            if (
                rss >= args.cap
                or used - low >= 8
                or level not in (1, 2)
                or free < FREE
                or time.time() >= args.until
            ):
                raise SystemExit("Stopped for RAM, swap, pressure or slot deadline")
            now = time.monotonic()
            if now - last >= 0.5:
                _, state = preflight(FLOOR, FREE)
                last = now
                report["min_available_gib"] = min(
                    report["min_available_gib"], state["available_gib"]
                )
            time.sleep(0.02)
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
    if job.returncode or report["child_peak_mib"] >= args.cap:
        raise SystemExit("Unsuccessful guarded job")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--start", type=utc, required=True)
    parser.add_argument("--until", type=utc, required=True)
    parser.add_argument("--cap", type=int, required=True)
    args = parser.parse_args()
    if sys.platform != "darwin" or Path.cwd() != ROOT:
        raise SystemExit("Only run on the local Mac in the repository")
    if not args.start <= time.time() < args.until or not 90 <= args.cap <= 960:
        raise SystemExit("Outside slot or limits")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    if os.environ.get("EXTERNAL_SUPERVISOR") == str(os.getppid()):
        run(args.stage, args.until)
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "serial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(args)


if __name__ == "__main__":
    main()
