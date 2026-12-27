from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

STAGES = ("listen", "project", "decode")
OUT = Path("out/ears_focus")


@dataclass(frozen=True)
class Sample:
    available_gib: float
    free_swap_mib: float
    used_swap_mib: float
    swapouts: int
    level: int


def sample(memory):
    from guard_spoken_reasoning import pressure
    from synthesis_focus_guard import swap

    used, free = swap()
    available = memory.available()
    return Sample(available, free, used, int(memory.stats.remaining[3]), pressure())


def limits(current, first, low, peak=0, cap=755, launch=False):
    if current.level not in (1, 2):
        return "pressure"
    if current.swapouts != first.swapouts or current.used_swap_mib - low > (0 if launch else 16):
        return "swap_growth"
    if current.free_swap_mib < (1000 if launch else 900):
        return "free_swap"
    if current.available_gib < (7.2 if launch else 6.7):
        return "headroom"
    if peak >= cap:
        return "worker_memory"
    return None


def preflight(memory):
    status = subprocess.run(["colab-pool", "status"], stdin=subprocess.DEVNULL, capture_output=True,
                            timeout=15, text=True, check=True)
    for line in status.stdout.splitlines():
        if "Memory:" in line:
            print(line.strip(), flush=True)
    first = sample(memory)
    print(asdict(first), flush=True)
    reason = limits(first, first, first.used_swap_mib, launch=True)
    if reason:
        raise SystemExit(f"No safe launch: {reason}")
    raw = subprocess.check_output(["vm_stat"], text=True, stdin=subprocess.DEVNULL, timeout=4)
    if int(re.search(r"(?m)^Swapouts:\s+(\d+)\.", raw)[1]) != first.swapouts:
        raise SystemExit("Swapout counters disagree or changed")
    low = first.used_swap_mib
    with subprocess.Popen(["vm_stat", "-c", "11", "1"], stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, text=True) as monitor:
        try:
            for line in monitor.stdout:
                if line.lstrip()[:1].isdigit():
                    current = sample(memory)
                    reason = limits(current, first, low, launch=True)
                    if reason:
                        raise SystemExit(f"Unstable launch: {reason}")
                    low = min(low, current.used_swap_mib)
            if monitor.wait(timeout=2):
                raise SystemExit("Memory monitor exited unexpectedly")
        finally:
            if monitor.poll() is None:
                monitor.terminate()
    current = sample(memory)
    reason = limits(current, first, low, launch=True)
    if reason:
        raise SystemExit(f"Unstable launch: {reason}")
    return current


def now():
    return datetime.now(timezone.utc)


def supervise(memory, first, stage, until):
    from guard_spoken_reasoning import environment, usage

    start = sample(memory)
    reason = limits(start, first, first.used_swap_mib, launch=True)
    if reason or now() >= until:
        raise SystemExit(f"No safe window: {reason or 'slot_end'}")
    cap = 1390 if start.available_gib >= 9.4 else 755
    peak = 0.
    low = start.used_swap_mib
    available = start.available_gib
    free = start.free_swap_mib
    started = monotonic()
    stamp = now().isoformat()
    env = environment() | {"EARS_FOCUS_GUARD": str(os.getpid()), "PYTHONPATH": "src:scripts"}
    child = subprocess.Popen([sys.executable, "-u", "-m", "scripts.ears_focus", stage],
                             env=env, stdin=subprocess.DEVNULL)
    try:
        while child.poll() is None:
            try:
                info = usage(child.pid)
            except OSError:
                if child.poll() is not None:
                    break
                raise
            peak = max(peak, max(info.resident_bytes, info.physical_bytes, info.peak_physical_bytes) / 2**20)
            current = sample(memory)
            low = min(low, current.used_swap_mib)
            available = min(available, current.available_gib)
            free = min(free, current.free_swap_mib)
            reason = "slot_end" if now() >= until else limits(current, first, low, peak, cap)
            if reason:
                break
            try:
                child.wait(timeout=.15)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
        end = sample(memory)
        reason = reason or limits(end, first, low, peak, cap)
        record = {"stage": stage, "started": stamp, "elapsed_s": monotonic() - started,
                  "peak_mib": peak, "cap_mib": cap, "exit": child.returncode, "stop": reason,
                  "min_available_gib": available, "min_free_swap_mib": free, "start": asdict(start), "end": asdict(end)}
        with (OUT / "guard.jsonl").open("a") as log:
            print(json.dumps(record, sort_keys=True), file=log)
        print(json.dumps(record), flush=True)
    if reason or child.returncode:
        raise SystemExit(f"Stopped {stage}: {reason or child.returncode}")


def main():
    from synthesis_focus_slot import MacMemory

    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=datetime.fromisoformat, required=True)
    parser.add_argument("--until", type=datetime.fromisoformat, required=True)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    args = parser.parse_args()
    if not args.start <= now() < args.until:
        raise SystemExit("Outside the reserved CPU slot")
    OUT.mkdir(parents=True, exist_ok=True)
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    with (OUT / "cpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        memory = MacMemory()
        first = preflight(memory)
        for stage in args.stages:
            supervise(memory, first, stage, args.until)


if __name__ == "__main__":
    main()
