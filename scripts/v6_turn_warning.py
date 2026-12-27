from __future__ import annotations

import fcntl
import hashlib
import json
import os
import select
import subprocess
import sys
import time
import unittest
from datetime import UTC, datetime
from pathlib import Path

from reasoning_floor_guard import ROOT, environment, preflight, pressure, swap, usage

RECORD = Path("experiments/encoder_v6/turn_warning")
PLAN = RECORD.with_name("turn_warning_plan.json")
OUT = RECORD.with_name("turn_warning_results.json")
LIMITS = json.loads(PLAN.read_bytes())["runtime"]
COMMAND = "PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=scripts:. nice -n 19 .venv/bin/python scripts/v6_turn_warning.py"
STAGES = ("test", "audit", "study", "verify")
SOURCES = [
    *sorted(Path("scripts").glob("v6_turn_warning*.py")),
    Path("tests/test_v6_turn_warning.py"),
]


def iso():
    return datetime.now(UTC).isoformat(timespec="seconds")


def command(*args):
    return subprocess.check_output(
        args, stdin=subprocess.DEVNULL, text=True, timeout=20
    ).strip()


def metadata():
    paths = [PLAN, *SOURCES]
    if command("git", "status", "--short", "--", *paths):
        raise SystemExit("Freeze trial code before fitting")
    return {
        "protocol": command("git", "log", "-1", "--format=%H", "--", PLAN),
        "implementation": command("git", "log", "-1", "--format=%H", "--", *SOURCES),
        "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "external_guard_sha256": {
            name: hashlib.sha256((Path("scripts") / name).read_bytes()).hexdigest()
            for name in (
                "reasoning_floor_guard.py",
                "guard_spoken_reasoning.py",
                "synthesis_focus_guard.py",
            )
        },
        "commands": [COMMAND + " " + step for step in STAGES],
        "python": sys.version.split()[0],
    }


def worker(stage):
    if stage == "test":
        tests = unittest.defaultTestLoader.discover("tests", "test_v6_turn_warning.py")
        result = unittest.TextTestRunner().run(tests)
        if not tests.countTestCases() or not result.wasSuccessful():
            raise SystemExit("Tests failed")
        return {"passed": tests.countTestCases()}
    import numpy as np

    from scripts.v6_turn_warning_data import read
    from scripts.v6_turn_warning_model import rolling, workspace
    from scripts.v6_turn_warning_score import decision, evaluate

    data = read()
    overview = {
        "voice_opportunities": len(data.call),
        "voice_calls": len(set(data.call)),
        "calendar_days": len(set(data.day)),
        "observed_targets": int((data.target >= 0).sum()),
        "feature_widths": {key: value.shape[1] for key, value in data.blocks.items()},
        "nonfinite_dense_before_train_imputation": {
            k: int((~np.isfinite(v)).sum()) for k, v in data.blocks.items()
        },
        "numpy": np.__version__,
    }
    if stage == "audit":
        return overview
    reports = {}
    timings = {}
    common_day = data.day == 4
    first_forecasts = {}
    buffer = workspace(data.blocks)
    for mode in ("expanding", "transport"):
        rows, folds, timing = rolling(data, mode == "transport", buffer)
        if mode == "expanding":
            first_forecasts = {k: p[common_day].copy() for k, p in rows.items()}
        elif not all(
            np.array_equal(first_forecasts[k], p[common_day]) for k, p in rows.items()
        ):
            raise SystemExit(
                "Additional future recording days changed common-day predictions"
            )
        reports[mode] = evaluate(data, rows) | {"folds": folds}
        timings[mode] = timing
    overview["identical_predictions_at_common_cutoff"] = len(first_forecasts)
    return {
        "results": {"decision": decision(**reports), "membership": overview, **reports},
        "timing": timings,
    }


def resident(pid):
    stats = usage(pid)
    return (
        max(stats.resident_bytes, stats.peak_physical_bytes, stats.physical_bytes)
        / 2**20
    )


def guarded(stage):
    minimum = LIMITS["available_gib"]
    floor = LIMITS["free_swap_mib"]
    cap = LIMITS["combined_mib_cap"]
    lines = command("colab-pool", "status").splitlines()
    for line in lines:
        if line.lstrip().startswith(("Memory:", "vm ", "mac ")):
            print("|".join(line.split("|")[:2]), flush=True)
    old, before = preflight(minimum, floor)
    time.sleep(5)
    low, initial = preflight(minimum, floor)
    if old < low or initial["swapouts"] != before["swapouts"]:
        raise SystemExit("Unstable preflight")
    start = last = time.monotonic()
    deadline = datetime.fromisoformat(LIMITS["allowed_utc"][1])
    now = datetime.now(UTC)
    if now.date() == deadline.date():
        if now < datetime.fromisoformat(LIMITS["allowed_utc"][0]) or now >= deadline:
            raise SystemExit("Outside registered CPU window")
        timeout = min(105, (deadline - now).total_seconds())
    else:
        timeout = 105
    guard = {
        "start_utc": iso(),
        "initial": initial,
        "stage": stage,
        "combined_peak_mib": 0.0,
        "worker_peak_mib": 0.0,
        "max_pressure": 0,
        "min_available_gib": initial["available_gib"],
        "min_free_mib": initial["free_mib"],
        "max_growth_mib": 0.0,
    }
    child = subprocess.Popen(
        [sys.executable, "-u", __file__, "worker", stage],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        env=environment()
        | {
            "TURN_WARNING_PARENT": str(os.getpid()),
            "CUDA_VISIBLE_DEVICES": "",
            "ARROW_NUM_THREADS": "1",
        },
    )
    chunks = []
    try:
        while child.poll() is None:
            try:
                worker_peak = resident(child.pid)
                peak = worker_peak + resident(os.getpid())
            except OSError:
                if child.poll() is not None:
                    break
                raise
            current, free = swap()
            low = min(low, current)
            level = pressure()
            guard["combined_peak_mib"] = max(guard["combined_peak_mib"], peak)
            guard["worker_peak_mib"] = max(guard["worker_peak_mib"], worker_peak)
            guard["max_growth_mib"] = max(guard["max_growth_mib"], current - low)
            guard["min_free_mib"] = min(guard["min_free_mib"], free)
            guard["max_pressure"] = max(guard["max_pressure"], level)
            clock = time.monotonic()
            if (
                level not in (1, 2)
                or free < floor
                or current - low >= LIMITS["swap_growth_mib"]
                or peak >= cap - 10
                or clock - start > timeout
            ):
                raise SystemExit("External resource guard stopped worker")
            if clock - last >= 0.8:
                _, state = preflight(minimum, floor)
                guard["min_available_gib"] = min(
                    guard["min_available_gib"], state["available_gib"]
                )
                last = clock
            if select.select([child.stdout], [], [], 0.005)[0]:
                chunks.append(os.read(child.stdout.fileno(), 65536))
        chunks.append(child.stdout.read())
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=4)
        child.stdout.close()
        guard.update(
            end_utc=iso(),
            duration_s=round(time.monotonic() - start, 5),
            exit=child.returncode,
        )
        print(json.dumps(guard), flush=True)
    if child.returncode or guard["combined_peak_mib"] >= cap:
        raise SystemExit("Worker failed")
    return json.loads(b"".join(chunks)), guard


def main(stage):
    if stage not in STAGES or sys.platform != "darwin" or Path.cwd() != ROOT:
        raise SystemExit("Use test, audit, study or verify on the local Mac")
    if stage == "study" and OUT.exists():
        raise SystemExit("Trial already saved, use verify")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    if stage in ("study", "verify"):
        info = metadata()
    result, guard = guarded(stage)
    if stage in ("test", "audit"):
        print(json.dumps(result))
        return
    if stage == "verify":
        saved = json.loads(OUT.read_bytes())
        if (
            saved["results"] != result["results"]
            or saved["provenance"]["sha256"] != info["sha256"]
            or saved["provenance"]["external_guard_sha256"]
            != info["external_guard_sha256"]
        ):
            raise SystemExit("Replay differs")
        print("Exact forward and fixed transport replay verified")
        return
    encoded = (
        json.dumps(
            {"provenance": info, "guard": guard, **result}, allow_nan=False, indent=2
        )
        + "\n"
    )
    with OUT.open("x") as stream:
        stream.write(encoded)
    print(json.dumps(result["results"]["decision"]))


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"] and os.environ.get("TURN_WARNING_PARENT") == str(
        os.getppid()
    ):
        print(json.dumps(worker(sys.argv[2]), allow_nan=False))
    else:
        with Path(__file__).open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            main(*sys.argv[1:])
