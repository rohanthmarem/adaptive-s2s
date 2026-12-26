import argparse
import json
import os
import re
import resource
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, sleep

import synthesis_focus_guard as limits
from action_transfer_stage import CACHE
from guard_spoken_reasoning import environment, pressure, usage


def snapshot():
    stats = subprocess.check_output(["vm_stat"], stdin=subprocess.DEVNULL, text=True, timeout=3)
    pages = int(re.search(r"File-backed pages:\s+(\d+)", stats)[1])
    size = int(re.search(r"page size of (\d+) bytes", stats)[1])
    swapouts = int(re.search(r"Swapouts:\s+(\d+)", stats)[1])
    return pages * size / 2**30, swapouts


def stable_preflight(contour=False, support=False, replay=False):
    before, swapouts = snapshot()
    started = monotonic()
    limits.MIN_FREE_SWAP_MIB = 900 if contour else 1100
    minimum = 6.2 if contour else 6.3
    if support or replay:
        minimum = 6.0 if replay else 6.1
    used, available = limits.preflight(minimum)
    remaining = (5 if contour else 3) - (monotonic() - started)
    if remaining > 0:
        sleep(remaining)
    after, current = snapshot()
    _, free = limits.swap()
    page_report = {
        "before_GiB": before,
        "after_GiB": after,
        "swapouts": current - swapouts,
        "seconds": monotonic() - started,
        "free_mib": free,
    }
    print(page_report, flush=True)
    if (
        min(before, after) < 2.7
        or current != swapouts
        or free < limits.MIN_FREE_SWAP_MIB
        or pressure() not in (1, 2)
    ):
        raise SystemExit("Insufficient file-backed pages or swap stability")
    return used, available, page_report


def guard(script, args, seconds, cap):
    support = script == "action_transfer_support.py"
    replay = script == "action_transfer_replay.py"
    contour = replay or support or script in {"action_transfer_contour.py", "action_transfer_exposure.py"}
    if not contour and script not in {
        "action_transfer_draft.py",
        "action_transfer_readout.py",
        "action_transfer_audit.py",
    }:
        raise ValueError("Expected a draft experiment")
    memory_limit = 540 if contour else 720
    if not 0 < cap <= (200 if replay else memory_limit) or not 0 < seconds <= 7200:
        raise ValueError("Invalid local resource limits")
    os.setpriority(os.PRIO_PROCESS, 0, 16)
    initial, available, page_report = stable_preflight(contour, support, replay)
    started = monotonic()
    peak = growth = 0.0
    least_free = float("inf")
    stop = None

    def sample():
        nonlocal peak, growth, least_free
        used, free = limits.swap()
        growth = max(growth, used - initial)
        least_free = min(least_free, free)
        if free < 750 or growth >= 16:
            return "swap"
        if monotonic() - started >= seconds:
            return "time"
        return limits.stop_reason(pressure(), peak, growth, cap)

    target = Path(__file__).with_name(script)
    if sample():
        raise SystemExit("Insufficient memory before launch")
    env = environment() | {"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.Popen(
        [sys.executable, "-B", "-u", str(target), *args], stdin=subprocess.DEVNULL, env=env
    )
    try:
        while proc.poll() is None:
            try:
                u = usage(proc.pid)
            except OSError:
                if proc.poll() is None:
                    raise
                break
            peak = max(peak, max(u.resident_bytes, u.physical_bytes, u.peak_physical_bytes) / 2**20)
            stop = sample()
            if stop:
                break
            try:
                proc.wait(timeout=0.08)
            except subprocess.TimeoutExpired:
                continue
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        peak = max(peak, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20)
        stop = stop or sample()
        report = {
            "ended_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "script": script,
            "args": args,
            "cap_mib": cap,
            "pressure": pressure(),
            "available_before_gb": available,
            "preflight": page_report,
            "status": proc.returncode,
            "elapsed": round(monotonic() - started, 3),
            "peak_mib": round(peak, 3),
            "growth_mib": round(growth, 3),
            "min_swap_free_mib": round(least_free, 3),
            "stop": stop,
        }
        print(json.dumps(report), flush=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        with (CACHE / "guard.jsonl").open("a") as stream:
            print(json.dumps(report), file=stream)
    if stop or proc.returncode:
        raise SystemExit(75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--cap", type=int, default=720)
    parser.add_argument("script")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    guard(args.script, args.args, args.seconds, args.cap)
