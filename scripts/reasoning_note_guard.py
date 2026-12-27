import argparse
import fcntl
import json
import os
import resource
import runpy
import signal
import sys
import time
import unittest
from datetime import UTC, datetime

from reasoning_floor_guard import preflight, pressure, swap, usage
from reasoning_note_archive import OUT, ROOT, require


def timestamp():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def execute(stage):
    if stage == "tests":
        suite = unittest.defaultTestLoader.discover("tests", "test_reasoning_note_*.py")
        status = unittest.TextTestRunner().run(suite)
        require(
            status.wasSuccessful() and not status.skipped and status.testsRun,
            "Test failure",
        )
        return
    runpy.run_module("reasoning_note_" + stage, run_name="__main__")


def supervise(args):
    require(
        sys.platform == "darwin" and sys.flags.no_site and ROOT == ROOT.cwd(),
        "Run locally from the repository with python -S",
    )
    deadline = datetime.fromisoformat(args.until)
    require(
        deadline.tzinfo == UTC and time.time() + 7 < deadline.timestamp(),
        "Provide a valid approved UTC deadline",
    )
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    old, before = preflight(7.6, 700)
    require(before["pressure"] == 1, "Memory pressure")
    time.sleep(5)
    low, ready = preflight(7.6, 700)
    require(
        ready["pressure"] == 1
        and low <= old
        and ready["swapouts"] == before["swapouts"],
        "Swap unstable",
    )
    cap = 150 if args.stage in {"meter", "parity"} else 100
    report = {
        "start": timestamp(),
        "args": sys.argv[1:],
        "cap_mib": cap,
        "peak_mib": 0,
        "growth_mib": 0,
        "pressure": 1,
        "free_mib": ready["free_mib"],
        "ok": False,
    }
    started = time.monotonic()
    cost = time.process_time()

    def check(*_):
        nonlocal low
        state = usage(os.getpid())
        rss = (
            max(
                state.resident_bytes,
                state.physical_bytes,
                state.peak_physical_bytes,
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            / 2**20
        )
        used, free = swap()
        low = min(low, used)
        level = pressure()
        report["growth_mib"] = max(report["growth_mib"], used - low)
        report["free_mib"] = min(report["free_mib"], free)
        report["pressure"] = max(report["pressure"], level)
        report["peak_mib"] = max(report["peak_mib"], rss)
        if (
            level != 1
            or used > low
            or free < 700
            or rss >= cap
            or time.time() >= deadline.timestamp() - 0.25
        ):
            raise SystemExit("Memory, swap or time stop")

    try:
        check()
        signal.signal(signal.SIGALRM, check)
        signal.setitimer(signal.ITIMER_REAL, 0.04, 0.04)
        sys.argv = [args.stage, *args.options]
        execute(args.stage)
        require(
            not {"numpy", "torch", "onnxruntime", "mlx", "pyarrow", "scipy"}
            & sys.modules.keys(),
            "Unexpected import",
        )
        check()
        report["ok"] = True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        report.update(
            end=timestamp(),
            elapsed_s=round(time.monotonic() - started, 6),
            cpu_s=round(time.process_time() - cost, 6),
        )
        with (OUT / "runs.jsonl").open("a") as stream:
            print(json.dumps(report), file=stream)
        print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", required=True)
    parser.add_argument(
        "stage",
        choices=(
            "archive",
            "tests",
            "data",
            "labels",
            "meter",
            "parity",
            "replay",
            "score",
            "check",
            "transfer",
        ),
    )
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "guard.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(args)


if __name__ == "__main__":
    main()
