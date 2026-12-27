import fcntl
import json
import os
import resource
import signal
import subprocess
import sys
import time
import unittest
from datetime import UTC, datetime
from pathlib import Path

from reasoning_floor_guard import ROOT, environment, preflight, pressure, swap, usage

OUT = Path("experiments/encoder_v6/interview_fusion_results.json")
PLAN = OUT.with_name("interview_fusion_plan.json")
REPLAY = OUT.with_name("interview_fusion_replay.json")
NUMERICS = OUT.with_name("interview_fusion_numerics.json")
CONFIG = json.loads(PLAN.read_bytes())["runtime"]
COMMAND = "PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=scripts:. nice -n 19 .venv/bin/python scripts/v6_interview_fusion.py"
SOURCES = [
    *sorted(Path("scripts").glob("v6_interview_fusion*.py")),
    Path("tests/test_v6_interview_fusion.py"),
]
GUARDS = [
    Path("scripts") / name
    for name in (
        "reasoning_floor_guard.py",
        "guard_spoken_reasoning.py",
        "synthesis_focus_guard.py",
    )
]


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def invoke(*args):
    return subprocess.check_output(
        args, stdin=subprocess.DEVNULL, text=True, timeout=20
    ).strip()


def provenance():
    import numpy as np
    import pyarrow as pa

    from scripts.v6_interview_fusion_data import sha

    files = [*SOURCES, PLAN, REPLAY]
    if invoke("git", "status", "--short", "--", *files):
        raise SystemExit("Freeze all study sources first")
    return {
        "source_revision": invoke("git", "log", "-1", "--format=%H", "--", *SOURCES),
        "registration_revision": invoke("git", "log", "-1", "--format=%H", "--", PLAN),
        "replay_revision": invoke("git", "log", "-1", "--format=%H", "--", REPLAY),
        "source_sha256": {str(p): sha(p) for p in [*files, *GUARDS]},
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pyarrow": pa.__version__,
        "commands": [
            f"{COMMAND} {stage}"
            for stage in ("test", "audit", "probe", "study", "verify")
        ],
        "redistributed_rows": 0,
    }


def execute(stage):
    if stage == "test":
        suite = unittest.defaultTestLoader.discover(
            "tests", "test_v6_interview_fusion*.py"
        )
        if (
            not suite.countTestCases()
            or not unittest.TextTestRunner().run(suite).wasSuccessful()
        ):
            raise SystemExit("Synthetic checks failed")
        return
    from scripts.v6_interview_fusion_data import read, require
    from scripts.v6_interview_fusion_metrics import evaluate
    from scripts.v6_interview_fusion_model import crossfit
    from scripts.v6_interview_fusion_replay import arithmetic_probe, comparison

    if stage == "probe":
        return {"arithmetic_probe": arithmetic_probe()}
    clips, y, raw, prior, audit = read()
    if stage == "audit":
        print(json.dumps(audit))
        return
    metadata = provenance()
    start = time.monotonic()
    forecasts, choices, curves = crossfit(clips, y)
    elapsed = time.monotonic() - start
    metrics = evaluate(clips, y, raw, forecasts, prior)
    results = {
        "inputs": audit,
        "selection": choices,
        "inner_criteria": curves,
        **metrics,
    }
    results["numerical_replay"] = comparison(results)
    if stage == "verify":
        original = json.loads(OUT.read_bytes())
        require(original["results"] == results, "OOF or aggregate replay mismatch")
        require(
            metadata["source_sha256"] == original["provenance"]["source_sha256"],
            "Implementation changed",
        )
        print("Verified all scores, choices, folds and paired intervals")
        return
    return {
        "provenance": metadata,
        "results": results,
        "crossfit_wall_seconds": round(elapsed, 5),
    }


def run(stage):
    if (
        stage not in {"test", "audit", "probe", "study", "verify"}
        or sys.platform != "darwin"
        or Path.cwd() != ROOT
    ):
        raise SystemExit(
            "Use test, audit, probe, study or verify from local project root"
        )
    if stage == "study" and OUT.exists():
        raise SystemExit("Results already recorded. Use verify")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    os.environ.update(
        environment() | {"ARROW_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
    )
    available = CONFIG["minimum_available_gib"]
    free_limit = CONFIG["minimum_swap_free_mib"]
    status = invoke("colab-pool", "status")
    for line in status.splitlines():
        if line.lstrip().startswith(("Memory:", "mac ", "vm ")):
            print("|".join(line.split("|")[:2]), flush=True)
    before, initial = preflight(available, free_limit)
    time.sleep(5)
    low, ready = preflight(available, free_limit)
    if low > before or initial["swapouts"] != ready["swapouts"]:
        raise SystemExit("New swapouts during preflight")
    start = time.monotonic()
    last_memory = start
    guard = {
        "stage": stage,
        "start_utc": now(),
        "initial": ready,
        "peak_mib": 0,
        "growth_mib": 0,
        "pressure": 0,
        "min_available_gib": ready["available_gib"],
        "min_swap_mib": ready["free_mib"],
    }

    def enforce(*_):
        nonlocal low, last_memory
        values = usage(os.getpid())
        peak = (
            max(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                values.resident_bytes,
                values.physical_bytes,
                values.peak_physical_bytes,
            )
            / 2**20
        )
        current, free = swap()
        low = min(low, current)
        level = pressure()
        guard["peak_mib"] = max(guard["peak_mib"], peak)
        guard["growth_mib"] = max(guard["growth_mib"], current - low)
        guard["pressure"] = max(guard["pressure"], level)
        guard["min_swap_mib"] = min(guard["min_swap_mib"], free)
        if (
            level not in (1, 2)
            or peak >= CONFIG["stop_peak_mib"]
            or free < free_limit
            or current - low >= CONFIG["stop_growth_mib"]
        ):
            raise SystemExit("Stopped at CPU resource guard")
        if time.monotonic() - last_memory >= 1:
            _, state = preflight(available, free_limit)
            guard["min_available_gib"] = min(
                guard["min_available_gib"], state["available_gib"]
            )
            last_memory = time.monotonic()
        signal.setitimer(signal.ITIMER_REAL, 0.04)

    try:
        signal.signal(signal.SIGALRM, enforce)
        enforce()
        report = execute(stage)
        signal.setitimer(signal.ITIMER_REAL, 0)
        enforce()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        guard.update(end_utc=now(), wall_seconds=round(time.monotonic() - start, 5))
        print(json.dumps(guard), flush=True)
    if report:
        encoded = (
            json.dumps({**report, "guard": guard}, indent=2, allow_nan=False) + "\n"
        )
        if stage == "probe":
            print(encoded)
            if not NUMERICS.exists():
                with NUMERICS.open("x") as stream:
                    stream.write(encoded)
            if any(
                row["direct_mismatches"]
                for row in report["arithmetic_probe"]["products"]
            ):
                raise SystemExit("Explicit contraction mismatch")
            return
        with OUT.open("x") as stream:
            stream.write(encoded)
        print(
            json.dumps(
                report["results"]["ordinal"]["all"]["comparisons"]["fusion-text"]
            )
        )


if __name__ == "__main__":
    with Path(__file__).open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(*sys.argv[1:])
