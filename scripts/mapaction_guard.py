from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time

import synthesis_focus_guard as guard

from scripts.mapaction_data import FOLDS, OUT, SPEC, score_path


def memory():
    source = subprocess.run(
        ["vm_stat"], check=True, text=True, capture_output=True, timeout=3, stdin=subprocess.DEVNULL
    ).stdout
    size = int(re.search(r"page size of (\d+) bytes", source)[1]) / 2**20
    stats = {k: int(v) for k, v in re.findall(r"^([^:\n]+):\s+(\d+)\.", source, flags=re.MULTILINE)}
    return {
        "free_and_purgeable_mib": round((stats["Pages free"] + stats["Pages purgeable"]) * size, 2),
        "backed_mib": round(stats["File-backed pages"] * size, 2),
        "swapouts": stats["Swapouts"],
    }


def tasks(stage):
    if stage == "audio":
        yield ["-m", "scripts.mapaction_audio"]
    if stage == "tests":
        yield ["-m", "unittest", "discover", "-s", "tests", "-p", "test_mapaction*.py"]
    if stage == "fit":
        for arm in SPEC["arms"]:
            for group in FOLDS:
                if not score_path(arm, group).exists():
                    yield ["-m", "scripts.mapaction_fit", arm, str(group)]
    if stage == "calibrate":
        for arm in SPEC["arms"]:
            if not (OUT / "predictions" / (arm + ".json")).exists():
                yield ["-m", "scripts.mapaction_calibrate", arm]
    if stage == "report":
        yield ["-S", "-m", "scripts.mapaction_report", "--freeze"]
    if stage == "audit":
        yield ["-S", "-m", "scripts.mapaction_audit"]
    if stage == "join":
        yield [
            "-S",
            "-m",
            "scripts.mapaction_report",
            "--lock-sha",
            "23f4a55526451dc48483f1f7730ba38ab114e18ca2338611d8e1d038727a7a4f",
        ]


def run(command, context, deadline, initial_swap):
    begin = time.monotonic()
    child = subprocess.Popen(
        [sys.executable, *command],
        env=guard.environment(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        text=True,
    )
    peak = growth = 0
    stop = None
    try:
        while child.poll() is None:
            try:
                values = guard.usage(child.pid)
            except OSError:
                if child.poll() is None:
                    raise
                break
            peak = max(
                peak, max(values.resident_bytes, values.physical_bytes, values.peak_physical_bytes) / 2**20
            )
            used, free = guard.swap()
            growth = max(growth, used - initial_swap)
            stop = guard.stop_reason(guard.pressure(), peak, growth, cap=176)
            if growth >= 16 or free < 350:
                stop = "swap"
            if time.monotonic() > deadline:
                stop = "duration"
            if stop:
                break
            try:
                child.wait(timeout=0.035)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(2)
    raw = child.stdout.read()
    try:
        meta = json.loads(raw)
    except ValueError:
        meta = {"output": raw[-300:]}
    peak = max(peak, meta.get("peak_mib", 0))
    growth = max(growth, guard.swap()[0] - initial_swap)
    status = {
        "utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "job": command,
        **context,
        "elapsed": round(time.monotonic() - begin, 4),
        "peak": round(peak, 2),
        "swap": round(growth, 3),
        "returncode": child.returncode,
        "stop": stop,
        "output": meta,
    }
    with (OUT / "timings.jsonl").open("a") as log:
        log.write(json.dumps(status, sort_keys=True) + "\n")
    print(command[-2:], round(peak, 2), status["elapsed"], growth, stop, str(meta)[:320], flush=True)
    if child.returncode or stop or peak >= 176 or growth >= 16:
        raise SystemExit(75)


def execute(stage, limit, count):
    os.setpriority(os.PRIO_PROCESS, 0, 18)
    OUT.mkdir(parents=True, exist_ok=True)
    guard.MIN_FREE_SWAP_MIB = 350
    initial_swap, available = guard.preflight(6.8)
    deadline = time.monotonic() + limit
    for i, command in enumerate(tasks(stage)):
        if i >= count:
            break
        state = memory()
        cutoff = min(time.monotonic() + 6, deadline - 3)
        while state["free_and_purgeable_mib"] < 330 and time.monotonic() < cutoff:
            time.sleep(0.4)
            state = memory()
        used, free = guard.swap()
        if (
            time.monotonic() >= deadline - 2
            or guard.pressure() not in (1, 2)
            or free < 350
            or used - initial_swap >= 16
            or state["free_and_purgeable_mib"] < 330
            or state["backed_mib"] < 4000
        ):
            raise SystemExit(f"Insufficient headroom {state}")
        run(command, {**state, "available": available, "swap_free": round(free, 2)}, deadline, initial_swap)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("audio", "tests", "fit", "calibrate", "report", "join", "audit"))
    p.add_argument("--limit", type=int, default=90)
    p.add_argument("--count", type=int, default=64)
    args = p.parse_args()
    execute(args.stage, args.limit, args.count)
