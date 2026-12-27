from __future__ import annotations

import argparse
import fcntl
import os
import re
import resource
import subprocess
import sys
from time import monotonic

from guard_spoken_reasoning import environment, pressure, usage
from spoken_reasoning import ROOT, encode
from synthesis_focus_guard import OUT, swap


def snapshot():
    raw = subprocess.check_output(["vm_stat"], stdin=subprocess.DEVNULL, text=True, timeout=3)
    page = int(re.search(r"page size of (\d+) bytes", raw)[1])
    stats = {name: int(value) for name, value in re.findall(r"^([^:\n]+):\s+(\d+)\.", raw, re.M)}
    used, free = swap()
    return dict(
        immediate=(stats["Pages free"] + stats["Pages purgeable"]) * page / 2**20,
        backed=stats["File-backed pages"] * page / 2**30, outs=stats["Swapouts"],
        used=used, free=free, level=pressure(),
    )


def check(first, current, low, peak, launch=False):
    if current["level"] not in (1, 2) or current["free"] < 350:
        return "pressure"
    if current["used"] > low or current["outs"] != first["outs"]:
        return "swap"
    if peak >= 200:
        return "memory"
    if launch and (current["immediate"] <= 400 or current["backed"] < 4.5):
        return "headroom"
    return None


def ready(first, seconds):
    current = snapshot()
    low = first["used"]
    if not seconds or check(first, current, low, 0, launch=True) != "headroom":
        return current
    print(encode(current), flush=True)
    low = min(low, current["used"])
    with subprocess.Popen(
        ["vm_stat", "-c", str(seconds + 1), "1"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True,
    ) as vm:
        try:
            for line in vm.stdout:
                if not line.lstrip()[:1].isdigit():
                    continue
                current = snapshot()
                if check(first, current, low, 0, launch=True) != "headroom":
                    if current["used"] > low:
                        raise SystemExit("Swap increased while waiting")
                    break
                low = min(low, current["used"])
        finally:
            if vm.poll() is None:
                vm.terminate()
    return current


def supervise(stage, seconds):
    first = snapshot()
    subprocess.run(
        ["colab-pool", "status"], check=True, timeout=15, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
    )
    initial = ready(first, seconds)
    print(encode(initial), flush=True)
    stop = check(first, initial, first["used"], 0, launch=True)
    if stop:
        raise SystemExit(f"No safe measurement window: {stop}")
    low = initial["used"]
    peak = 0
    started = monotonic()
    child = subprocess.Popen(
        [sys.executable, "-u", "scripts/synthesis_focus_waveform_study.py", stage], cwd=ROOT, stdin=subprocess.DEVNULL,
        env=environment() | {"SYNTHESIS_FOCUS_PARENT": str(os.getpid())},
    )
    try:
        while child.poll() is None:
            try:
                info = usage(child.pid)
            except OSError:
                if child.poll() is None:
                    raise
                break
            peak = max(peak, max(info.resident_bytes, info.physical_bytes, info.peak_physical_bytes) / 2**20)
            current = snapshot()
            low = min(low, current["used"])
            stop = check(first, current, low, peak)
            if stop:
                break
            try:
                child.wait(timeout=0.08)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
        peak = max(peak, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20)
        final = snapshot()
        stop = stop or check(first, final, low, peak)
        print(encode(dict(
            stop=stop, status=child.returncode, peak_mib=peak, seconds=monotonic() - started,
            swapouts=final["outs"] - first["outs"], growth_mib=max(0, final["used"] - low), level=final["level"],
        )), flush=True)
    if child.returncode or stop:
        raise SystemExit(75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("develop", "freeze", "evaluate"))
    parser.add_argument("--wait-s", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.wait_s <= 120:
        parser.error("Expected a bounded wait of at most two minutes")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(args.stage, args.wait_s)
