from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import monotonic

from scripts.ears_focus_guard import now, sample

OUT = Path("out/ears_locator")
CAP = {"listen": 680, "fit": 620, "verify": 400, "replay": 400, "score": 400}


def limits(current, first, low, peak=0, cap=680, launch=False):
    if current.level != 1:
        return "pressure"
    if current.available_gib < 8 or current.free_swap_mib < 800:
        return "headroom"
    if current.swapouts != first.swapouts or current.used_swap_mib > low + (0 if launch else 8):
        return "swap"
    if peak >= cap:
        return "worker_memory"
    return None


def preflight(memory):
    report = subprocess.check_output(["colab-pool", "status"], text=True, timeout=15, stdin=subprocess.DEVNULL)
    print(*(line.strip() for line in report.splitlines() if "Memory:" in line), flush=True)
    first = sample(memory)
    print(first, flush=True)
    if reason := limits(first, first, first.used_swap_mib, launch=True):
        raise SystemExit(reason)
    vm = subprocess.check_output(["vm_stat"], text=True, timeout=3, stdin=subprocess.DEVNULL)
    if int(vm.split("Swapouts:")[1].split(".")[0].strip()) != first.swapouts:
        raise SystemExit("Changed or incompatible swap counter")
    low = first.used_swap_mib
    with subprocess.Popen(["vm_stat", "-c", "11", "1"], stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, text=True) as monitor:
        try:
            for line in monitor.stdout:
                if line.lstrip()[:1].isdigit():
                    current = sample(memory)
                    if reason := limits(current, first, low, launch=True):
                        raise SystemExit(reason)
                    low = min(low, current.used_swap_mib)
            if monitor.wait(timeout=2):
                raise SystemExit("Memory monitor failed")
        finally:
            if monitor.poll() is None:
                monitor.terminate()
    current = sample(memory)
    if reason := limits(current, first, low, launch=True):
        raise SystemExit(reason)
    return current


def supervise(memory, first, stage, until, low):
    from guard_spoken_reasoning import environment, usage

    peak = growth = 0.
    start = sample(memory)
    cause = limits(start, first, low, launch=True)
    if cause or now() >= until:
        raise SystemExit(f"Cannot start {stage}: {cause or 'deadline'}")
    env = environment() | {"LOCATOR_SUPERVISOR": str(os.getpid()), "PYTHONPATH": "src:scripts"}
    module = "scripts.ears_locator" + (".replay" if stage in {"replay", "score"} else "")
    started = monotonic()
    worker = subprocess.Popen([sys.executable, "-u", "-m", module, stage], env=env, stdin=subprocess.DEVNULL)
    available = start.available_gib
    free = start.free_swap_mib
    try:
        while worker.poll() is None:
            try:
                info = usage(worker.pid)
            except OSError:
                if worker.poll() is None:
                    raise
                break
            peak = max(peak, max(info.resident_bytes, info.physical_bytes, info.peak_physical_bytes) / 2**20)
            cur = sample(memory)
            available = min(available, cur.available_gib)
            free = min(free, cur.free_swap_mib)
            low = min(low, cur.used_swap_mib)
            growth = max(growth, cur.used_swap_mib - low)
            cause = "deadline" if now() >= until else limits(cur, first, low, peak, CAP[stage])
            if cause:
                break
            try:
                worker.wait(timeout=.10)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait(timeout=5)
        end = sample(memory)
        cause = cause or limits(end, first, low, peak, CAP[stage])
        growth = max(growth, end.used_swap_mib - low)
        available = min(available, end.available_gib)
        free = min(free, end.free_swap_mib)
        item = {"stage": stage, "seconds": monotonic() - started, "peak_mib": peak, "stop": cause,
                "cap_mib": CAP[stage], "exit": worker.returncode, "min_available_gib": available,
                "min_free_swap_mib": free, "swap_growth_mib": growth, "swapouts": end.swapouts - first.swapouts,
                "ended_utc": now().isoformat()}
        with (OUT / "guard.jsonl").open("a") as log:
            print(json.dumps(item), file=log)
        print(item, flush=True)
    if cause or worker.returncode:
        raise SystemExit(f"Stopped {stage}: {cause or worker.returncode}")
    return min(low, end.used_swap_mib)


def main():
    sys.path.insert(0, str(Path("scripts").resolve()))
    from synthesis_focus_slot import MacMemory

    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True, type=datetime.fromisoformat)
    parser.add_argument("--until", required=True, type=datetime.fromisoformat)
    parser.add_argument("stages", nargs="+", choices=tuple(CAP))
    args = parser.parse_args()
    if not args.start <= now() < args.until:
        raise SystemExit("Outside the CPU reservation")
    OUT.mkdir(parents=True, exist_ok=True)
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    with (OUT / "cpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        memory = MacMemory()
        first = preflight(memory)
        low = first.used_swap_mib
        for stage in args.stages:
            low = supervise(memory, first, stage, args.until, low)


if __name__ == "__main__":
    main()
