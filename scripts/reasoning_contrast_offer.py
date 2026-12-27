from __future__ import annotations

import fcntl
import hashlib
import json
import os
import resource
import signal
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from reasoning_floor_guard import ROOT, environment, preflight, pressure, swap, usage

CACHE = ROOT / "out/reasoning_contrast_offer"
RECORD = ROOT / "experiments/reasoning"
PREFIX = "contrast_offer_"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def stamp():
    return datetime.now(UTC).isoformat(timespec="seconds")


def token(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=True).encode()).hexdigest()


def record(name):
    return RECORD / f"{PREFIX}{name}.json"


def write(path, obj, *, lines=False):
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", encoding="utf-8") as stream:
        if lines:
            for item in obj:
                print(
                    json.dumps(item, sort_keys=True, separators=(",", ":")), file=stream
                )
        else:
            print(
                json.dumps(obj, sort_keys=True, indent=2, allow_nan=False), file=stream
            )
    if path.exists():
        if digest(tmp) != digest(path):
            raise FileExistsError(f"Refusing to replace {path}")
        tmp.unlink()
    else:
        tmp.replace(path)


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Digest mismatch for {path}")
    return path


def records(name, hashes, folder="inputs"):
    with checked(CACHE / folder / name, hashes[name]).open() as stream:
        for line in stream:
            yield json.loads(line)


def dispatch(stage):
    if stage == "source":
        from reasoning_contrast_offer_source import collect

        collect()
    elif stage == "freeze":
        from reasoning_contrast_offer_design import freeze

        freeze()
    elif stage == "fit":
        from reasoning_contrast_offer_fit import predict

        predict()
    elif stage == "score":
        from reasoning_contrast_offer_audit import score

        score()
    else:
        raise SystemExit("Use source, freeze, fit or score")


def run(stage):
    if ROOT != Path.cwd() or sys.platform != "darwin":
        raise SystemExit("Run the guarded experiment in the macOS project root")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    os.environ.update(environment() | {"CUDA_VISIBLE_DEVICES": ""})
    CACHE.mkdir(parents=True, exist_ok=True)
    minimum, floor, limit = (
        (6.2, 650, 90) if stage in {"source", "freeze"} else (6.5, 750, 112)
    )
    with (CACHE / "serial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old, before = preflight(minimum, floor)
        time.sleep(5)
        low, start = preflight(minimum, floor)
        if low > old or start["swapouts"] != before["swapouts"]:
            raise SystemExit(f"Unstable swap at launch {start}")
        report = {
            "stage": stage,
            "start": start,
            "start_utc": stamp(),
            "ok": False,
            "peak_mib": 0,
            "growth_mib": 0,
            "cap_mib": limit,
            "minimum_free_mib": start["free_mib"],
            "minimum_available_gib": start["available_gib"],
            "max_pressure": start["pressure"],
        }
        begin = time.monotonic()
        next_vm = begin + 0.5

        def check(*_, finish=False):
            nonlocal low, next_vm
            now = time.monotonic()
            physical = usage(os.getpid())
            high = (
                max(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    physical.resident_bytes,
                    physical.peak_physical_bytes,
                    physical.physical_bytes,
                )
                / 2**20
            )
            level = pressure()
            used, free = swap()
            low = min(low, used)
            report["peak_mib"] = max(report["peak_mib"], high)
            report["growth_mib"] = max(report["growth_mib"], used - low)
            report["minimum_free_mib"] = min(report["minimum_free_mib"], free)
            report["max_pressure"] = max(report["max_pressure"], level)
            if (
                high >= limit
                or free < floor
                or level not in (1, 2)
                or used > low
                or now - begin > 98
            ):
                raise SystemExit("Stopped at the resource limit")
            if finish or now >= next_vm:
                next_vm = now + 0.5
                _, live = preflight(6.1, floor)
                report["minimum_available_gib"] = min(
                    report["minimum_available_gib"], live["available_gib"]
                )
                if live["swapouts"] != start["swapouts"]:
                    raise SystemExit("New swapouts")
            if not finish:
                signal.setitimer(signal.ITIMER_REAL, 0.04)

        try:
            signal.signal(signal.SIGALRM, check)
            check()
            dispatch(stage)
            signal.setitimer(signal.ITIMER_REAL, 0)
            check(finish=True)
            report["ok"] = True
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            report["wall_s"] = round(time.monotonic() - begin, 4)
            report["end_utc"] = stamp()
            with (CACHE / "guard.jsonl").open("a") as log:
                print(json.dumps(report), file=log)
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
