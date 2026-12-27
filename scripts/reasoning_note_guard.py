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

from reasoning_floor_guard import pressure, swap, usage
from reasoning_note_archive import OUT, ROOT, require
from synthesis_focus_slot import MacMemory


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
    memory = MacMemory()
    minimum = args.swap_free
    low, _ = swap()
    memory.available()
    first = memory.stats.remaining[3]
    for sample in range(21):
        if sample:
            time.sleep(0.25)
        used, free = swap()
        available = memory.available()
        require(
            pressure() == 1
            and available >= 8
            and free >= minimum
            and used <= low
            and first == memory.stats.remaining[3],
            f"Preflight deferred {available:.3f} GiB, {free:.2f} MiB free swap",
        )
        low = used
    cap = 150 if args.stage in {"meter", "parity"} else 100
    report = {
        "start": timestamp(),
        "args": sys.argv[1:],
        "cap_mib": cap,
        "peak_mib": 0,
        "growth_mib": 0,
        "pressure": 1,
        "free_mib": free,
        "min_gib": available,
        "swapouts": 0,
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
        available = memory.available()
        report["min_gib"] = min(report["min_gib"], available)
        report["swapouts"] = max(report["swapouts"], memory.stats.remaining[3] - first)
        if (
            level != 1
            or used > low
            or free < minimum
            or report["swapouts"]
            or available < (8 if minimum >= 760 else 7)
            or ("--pilot" in args.options and time.monotonic() - started >= 1)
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
    parser.add_argument("--swap-free", choices=(550, 700, 760), type=int, default=700)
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
