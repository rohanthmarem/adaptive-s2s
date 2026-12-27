import argparse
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
from reasoning_gap_data import CACHE

STAGES = (
    "pilot",
    "test",
    "vad",
    "features",
    "develop",
    "secondary",
    "lock_both",
    "score_both",
    "audit",
    "callback",
    "adapter",
)
FLOOR = 6.5
FREE = 500
CAP = 205


def stamp():
    return datetime.now(UTC).isoformat(timespec="seconds")


def tests():
    suite = unittest.defaultTestLoader.discover("tests", "test_reasoning_gap*.py")
    result = unittest.TextTestRunner().run(suite)
    if not result.testsRun or result.skipped or not result.wasSuccessful():
        raise SystemExit("Endpoint tests failed")


def work(stage, remaining):
    if stage == "adapter":
        from reasoning_gap_adapter_check import verify

        tests()
        verify()
        return
    if stage in ("test", "pilot"):
        tests()
        if stage == "test":
            return
    if stage in ("pilot", "vad"):
        from reasoning_gap_vad import run

        run(stage, remaining - 8)
    elif stage in ("secondary", "lock_both", "score_both"):
        from reasoning_gap_secondary import develop, lock, score

        {"secondary": develop, "lock_both": lock, "score_both": score}[stage]()
    elif stage == "callback":
        from reasoning_gap_callback import benchmark

        benchmark()
    elif stage == "audit":
        from reasoning_gap_audit import audit
        from reasoning_gap_data import EXPERIMENT, digest, require, script_hashes
        from reasoning_gap_recount import alternative
        from reasoning_gap_study import SCORES, committed

        prior = EXPERIMENT / "gap_audit.json"
        if prior.exists():
            record = json.loads(prior.read_bytes())
            committed(SCORES)
            require(
                record["results"] == digest(SCORES)
                and record["scripts"] == script_hashes("online", "audit"),
                "Stale primary audit",
            )
        else:
            audit()
        alternative()
    else:
        from reasoning_gap_study import run

        run(stage, remaining - 8)


def check_status():
    result = subprocess.check_output(
        ["colab-pool", "status"], text=True, stdin=subprocess.DEVNULL, timeout=20
    )
    for line in result.splitlines():
        if line.lstrip().startswith(("Memory:", "mac ", "vm ")):
            print("|".join(line.split("|")[:2]), flush=True)


def memory(pid):
    data = usage(pid)
    return (
        max(data.resident_bytes, data.physical_bytes, data.peak_physical_bytes) / 2**20
    )


def supervise(args):
    check_status()
    first, before = preflight(FLOOR, FREE)
    time.sleep(5)
    low, state = preflight(FLOOR, FREE)
    if low > first or state["swapouts"] != before["swapouts"]:
        raise SystemExit("Swap unstable over five seconds")
    if args.until - time.time() < 14:
        raise SystemExit("Slot expired before launch")
    report = {
        "stage": args.stage,
        "initial": state,
        "cap_mib": CAP,
        "start_utc": stamp(),
        "peak_combined_mib": 0,
        "swap_growth_mib": 0,
        "max_pressure": state["pressure"],
        "min_available_gib": state["available_gib"],
        "min_free_mib": state["free_mib"],
    }
    started = last = time.monotonic()
    job = subprocess.Popen(
        [sys.executable, __file__, *sys.argv[1:]],
        stdin=subprocess.DEVNULL,
        env=environment()
        | {
            "GAP_SUPERVISOR": str(os.getpid()),
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTORCH_ENABLE_MPS_FALLBACK": "0",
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
                rss >= CAP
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
            time.sleep(0.01)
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
    if job.returncode or report["child_peak_mib"] >= CAP:
        raise SystemExit("Unsuccessful guarded job")


def utc(value):
    result = datetime.fromisoformat(value)
    if result.tzinfo != UTC:
        raise ValueError("Supply the authorized UTC window")
    return result.timestamp()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--start", type=utc, required=True)
    parser.add_argument("--until", type=utc, required=True)
    args = parser.parse_args()
    if sys.platform != "darwin" or Path.cwd() != ROOT:
        raise SystemExit("Only run on the local Mac in the repository")
    if not args.start <= time.time() < args.until:
        raise SystemExit("Outside the reserved slot")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    if os.environ.get("GAP_SUPERVISOR") == str(os.getppid()):
        work(args.stage, args.until - time.time())
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "serial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(args)


if __name__ == "__main__":
    main()
