import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import UTC, datetime
from pathlib import Path

from scripts.v6_turn_warning import (
    ROOT,
    command,
    environment,
    iso,
    preflight,
    pressure,
    resident,
    swap,
)

PLAN = Path("experiments/encoder_v6/repair_forecast_plan.json")
LIMIT = json.loads(PLAN.read_bytes())["runtime"]
OUT = PLAN.with_name("repair_forecast_results.json")
TEST = Path("tests/test_v6_repair_forecast.py")
FILES = [PLAN, *sorted(Path("scripts").glob("v6_repair_forecast*.py")), TEST]


def worker(stage):
    if stage == "test":
        suite = unittest.defaultTestLoader.discover("tests", TEST.name)
        result = unittest.TextTestRunner().run(suite)
        if not result.testsRun or result.skipped or not result.wasSuccessful():
            raise SystemExit("Synthetic tests failed")
        return {"passed": result.testsRun}
    from scripts.v6_repair_forecast import read, study

    return study(*read())


def supervise(stage):
    for line in command("colab-pool", "status").splitlines():
        if line.lstrip().startswith(("Memory:", "vm ", "mac ")):
            print("|".join(line.split("|")[:2]), flush=True)
    minimum, floor = LIMIT["min_available_gib"], LIMIT["min_swap_free_mib"]
    old, before = preflight(minimum, floor)
    time.sleep(LIMIT["preflight_stable_s"])
    low, state = preflight(minimum, floor)
    if low > old or state["swapouts"] != before["swapouts"]:
        raise SystemExit("Unstable swap")
    opens, closes = map(datetime.fromisoformat, LIMIT["window_utc"])
    now = datetime.now(UTC)
    if now.date() == opens.date() and not opens <= now < closes:
        raise SystemExit("Outside reserved window")
    start = last = time.monotonic()
    deadline = start + min(
        100, (closes - now).total_seconds() if now.date() == opens.date() else 100
    )
    report = {
        "stage": stage,
        "start_utc": iso(),
        "initial": state,
        "max_pressure": 0,
        "combined_peak_mib": 0,
        "max_growth_mib": 0,
    }
    with tempfile.TemporaryFile() as stream:
        job = subprocess.Popen(
            [sys.executable, __file__, stage],
            stdin=subprocess.DEVNULL,
            stdout=stream,
            env=environment()
            | {"REPAIR_PARENT": str(os.getpid()), "CUDA_VISIBLE_DEVICES": ""},
        )
        try:
            while job.poll() is None:
                try:
                    rss = resident(job.pid) + resident(os.getpid())
                except OSError:
                    if job.poll() is not None:
                        break
                    raise
                used, free = swap()
                low = min(low, used)
                level = pressure()
                report["max_pressure"] = max(report["max_pressure"], level)
                report["combined_peak_mib"] = max(report["combined_peak_mib"], rss)
                report["max_growth_mib"] = max(report["max_growth_mib"], used - low)
                clock = time.monotonic()
                if (
                    level not in (1, 2)
                    or free < floor
                    or used - low >= LIMIT["abort_growth_mib"]
                    or rss >= LIMIT["stop_at_mib"]
                    or clock >= deadline
                ):
                    raise SystemExit("External guard stopped worker")
                if clock - last > 0.8:
                    preflight(minimum, floor)
                    last = clock
                time.sleep(0.005)
        finally:
            if job.poll() is None:
                job.kill()
                job.wait(timeout=3)
            report.update(
                end_utc=iso(),
                duration_s=round(time.monotonic() - start, 5),
                exit=job.returncode,
            )
            print(json.dumps(report), flush=True)
        if job.returncode:
            raise SystemExit("Worker failed")
        stream.seek(0)
        return json.load(stream), report


def main(stage):
    if (
        stage not in ("test", "study", "verify")
        or sys.platform != "darwin"
        or Path.cwd() != ROOT
    ):
        raise SystemExit("Run test, study or verify from the local repository")
    if stage == "study" and OUT.exists():
        raise SystemExit("Study already saved")
    if stage != "test" and command("git", "status", "--short", "--", *FILES):
        raise SystemExit("Commit source before fitting")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    ref = {
        "sha256": {str(k): hashlib.sha256(k.read_bytes()).hexdigest() for k in FILES},
        "commit": command("git", "log", "-1", "--format=%H", "--", *FILES),
    }
    payload, guard = supervise(stage)
    if stage == "test":
        print(json.dumps(payload))
    elif stage == "study":
        text = json.dumps(
            {"source": ref, "guard": guard, **payload}, allow_nan=False, indent=2
        )
        with OUT.open("x") as stream:
            stream.write(text + "\n")
        print(json.dumps(payload["results"]["decision"]))
    else:
        stored = json.loads(OUT.read_bytes())
        if (
            stored["source"]["sha256"] != ref["sha256"]
            or payload["results"] != stored["results"]
        ):
            raise SystemExit("Replay differs")
        print("Exact forecasts and scores verified")


if __name__ == "__main__":
    if os.environ.get("REPAIR_PARENT") == str(os.getppid()):
        print(json.dumps(worker(sys.argv[1]), allow_nan=False))
    else:
        with Path(__file__).open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            main(*sys.argv[1:])
