from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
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

BASE = Path("experiments/encoder_v6")
ORIGINAL = BASE / "warning_transfer_lock.json"
ORIGINAL_SHA = "7a8996758881a2740a711e97025d6cc00c203296eee295df009135f1c668b9b1"
LOCK = BASE / "warning_transfer_indexed_lock.json"
OUT = BASE / "warning_transfer_results.json"
FILES = [
    ORIGINAL,
    BASE / "warning_transfer_plan.json",
    Path("scripts/v6_warning_transfer.py"),
    Path("scripts/run_v6_warning_transfer.py"),
    Path("tests/test_v6_warning_transfer.py"),
]


def same_forecasts(result, original):
    keys = ("pair", "manifest_sha256")
    if any(result[key] != original[key] for key in keys):
        raise ValueError("Forecasts changed after restricting to indexed calls")


def provenance():
    if command("git", "status", "--short", "--", *FILES):
        raise SystemExit("Commit comparison code before locking")
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in FILES}


def worker(stage, manifest=None):
    if stage == "test":
        suite = unittest.defaultTestLoader.discover(
            "tests", "test_v6_warning_transfer.py"
        )
        count = suite.countTestCases()
        result = unittest.TextTestRunner().run(suite)
        if not count or not result.wasSuccessful():
            raise SystemExit("Synthetic verification failed")
        return {"passed": count - len(result.skipped), "skipped": len(result.skipped)}

    from scripts.v6_turn_warning_data import sha
    from scripts.v6_warning_transfer import (
        CACHE,
        forecasts,
        matched_corpus,
        replay,
    )

    if stage == "lock":
        payload = manifest.read_bytes()
        pair, _ = forecasts(CACHE, json.loads(payload))
        return {
            "pair": pair,
            "manifest_sha256": hashlib.sha256(payload).hexdigest(),
            "sha256": provenance(),
        }
    if not LOCK.exists() or command("git", "status", "--short", "--", LOCK):
        raise SystemExit("Commit both forecast digests first")
    saved = json.loads(LOCK.read_bytes())
    if saved["sha256"] != provenance():
        raise SystemExit("Comparison implementation changed")
    pair, arrays = forecasts(CACHE, saved["pair"])
    if pair != saved["pair"]:
        raise SystemExit("Pair lock drift")
    return {"lock_sha256": sha(LOCK), "results": replay(*matched_corpus(arrays))}


def guarded(args):
    for line in command("colab-pool", "status").splitlines():
        if line.lstrip().startswith(("Memory:", "vm ", "mac ")):
            print("|".join(line.split("|")[:2]), flush=True)
    baseline, initial = preflight(6.5, 400)
    time.sleep(5)
    low, after = preflight(6.5, 400)
    if low > baseline or initial["swapouts"] != after["swapouts"]:
        raise SystemExit("Unstable swap")
    guard = {
        "start_utc": iso(),
        "stage": args[0],
        "initial": after,
        "combined_mib_limit": 155,
        "combined_peak_mib": 0.0,
        "max_growth_mib": 0.0,
        "max_pressure": 0,
    }
    start = last = time.monotonic()
    with tempfile.TemporaryFile() as stream:
        job = subprocess.Popen(
            [sys.executable, __file__, "worker", *args],
            stdout=stream,
            stdin=subprocess.DEVNULL,
            env=environment()
            | {
                "WARNING_PARENT": str(os.getpid()),
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", str(ROOT / "src")),
            },
        )
        try:
            while job.poll() is None:
                try:
                    peak = resident(job.pid) + resident(os.getpid())
                except OSError:
                    if job.poll() is not None:
                        break
                    raise
                value, free = swap()
                low = min(low, value)
                level = pressure()
                guard["combined_peak_mib"] = max(peak, guard["combined_peak_mib"])
                guard["max_growth_mib"] = max(value - low, guard["max_growth_mib"])
                guard["max_pressure"] = max(level, guard["max_pressure"])
                now = time.monotonic()
                if (
                    level not in (1, 2)
                    or free < 400
                    or value - low >= 16
                    or peak >= 150
                    or now - start > 100
                ):
                    raise SystemExit("Resource limit")
                if now - last > 0.8:
                    preflight(6.5, 400)
                    last = now
                time.sleep(0.005)
        finally:
            if job.poll() is None:
                job.kill()
                job.wait(timeout=4)
            guard.update(
                end_utc=iso(),
                duration_s=round(time.monotonic() - start, 5),
                exit=job.returncode,
            )
            print(json.dumps(guard), flush=True)
        if job.returncode:
            raise SystemExit("Worker failed")
        stream.seek(0)
        return json.load(stream), guard


def main(args):
    if sys.platform != "darwin" or Path.cwd() != ROOT:
        raise SystemExit("Use the local Mac from the repository root")
    if not (
        len(args) == 2
        and args[0] == "lock"
        or len(args) == 1
        and args[0] in ("test", "study", "verify")
    ):
        raise SystemExit("Use test, lock MANIFEST, study or verify")
    stage = args[0]
    output = LOCK if stage == "lock" else OUT
    if stage in ("lock", "study") and output.exists():
        raise SystemExit("Write-once artifact already exists")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    if stage != "test":
        if hashlib.sha256(ORIGINAL.read_bytes()).hexdigest() != ORIGINAL_SHA:
            raise ValueError("Original forecast lock changed")
        if stage != "lock":
            same_forecasts(json.loads(LOCK.read_bytes()), json.loads(ORIGINAL.read_bytes()))
    result, guard = guarded(args)
    if stage == "lock":
        same_forecasts(result, json.loads(ORIGINAL.read_bytes()))
    if stage == "test":
        print(json.dumps(result))
    elif stage == "verify":
        saved = json.loads(OUT.read_bytes())
        saved.pop("guard")
        if saved != result:
            raise SystemExit("Replay differs")
        print("Exact transfer replay verified")
    else:
        text = json.dumps(result | {"guard": guard}, allow_nan=False, indent=2) + "\n"
        with output.open("x") as stream:
            stream.write(text)
        print(output)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"] and os.environ.get("WARNING_PARENT") == str(
        os.getppid()
    ):
        print(
            json.dumps(
                worker(sys.argv[2], Path(sys.argv[3]) if len(sys.argv) > 3 else None),
                allow_nan=False,
            )
        )
    else:
        with Path(__file__).open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            main(sys.argv[1:])
