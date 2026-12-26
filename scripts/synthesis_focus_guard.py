import ctypes
import fcntl
import os
import re
import resource
import subprocess
import sys
from datetime import datetime, timezone
from time import monotonic

from guard_spoken_reasoning import environment, pressure, usage
from spoken_reasoning import ROOT, encode

OUT = ROOT / "out/synthesis/focus"
CAP_MIB = 980
MAX_GROWTH_MIB = 16
MIN_FREE_SWAP_MIB = 900
MIN_AVAILABLE_GB = 7.4


class Swap(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_uint64), ("available", ctypes.c_uint64), ("used", ctypes.c_uint64),
        ("page_size", ctypes.c_uint32), ("encrypted", ctypes.c_int),
    ]


def swap():
    value = Swap()
    length = ctypes.c_size_t(ctypes.sizeof(value))
    lib = ctypes.CDLL(None, use_errno=True)
    if lib.sysctlbyname(b"vm.swapusage", ctypes.byref(value), ctypes.byref(length), None, 0):
        raise OSError(ctypes.get_errno(), "Cannot read Darwin swap usage")
    return value.used / 2**20, value.available / 2**20


def preflight(minimum=MIN_AVAILABLE_GB):
    if sys.platform != "darwin":
        raise RuntimeError("The measured Accelerate graph requires macOS")
    status = subprocess.run(
        ["colab-pool", "status"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, timeout=15, check=True,
    ).stdout
    memory = re.search(r"Memory:\s*([\d.]+) GB available", status)
    used, free = swap()
    available, level = float(memory[1]) if memory else 0, pressure()
    print(dict(available_gb=available, pressure=level, swap_free_mib=round(free)), flush=True)
    if level not in (1, 2) or available < minimum or free < MIN_FREE_SWAP_MIB:
        raise SystemExit("Insufficient CPU headroom, exiting before loading models")
    return used, available


def stop_reason(level, peak, growth, cap=CAP_MIB):
    if level not in (1, 2):
        return "pressure"
    if peak >= cap:
        return "memory"
    if growth > MAX_GROWTH_MIB:
        return "swap"
    return None


def launch_limits(stage, compact):
    if not compact:
        return *preflight(), CAP_MIB
    light = stage.endswith(("-score", "-detector"))
    used, available = preflight(6.75 if light else 7.1)
    return used, available, 400 if available < 7.1 else 735


def supervise(stage, command, compact):
    slot = None
    if stage.startswith("native-"):
        from synthesis_focus_slot import Slot

        slot = Slot()
        used, available, cap = slot.start()
    else:
        used, available, cap = launch_limits(stage, compact)
    started = monotonic()
    peak, growth, stop = 0.0, 0.0, None

    def check(level):
        nonlocal used, growth
        current, free = swap()
        if slot is not None:
            used = min(current, used)
        growth = max(growth, current - used)
        limit = slot.check(free) if slot is not None else None
        return stop_reason(level, peak, growth, cap) or limit

    env = environment() | {"SYNTHESIS_FOCUS_PARENT": str(os.getpid())}
    child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL)
    try:
        while child.poll() is None:
            try:
                stats = usage(child.pid)
            except OSError:
                if child.poll() is not None:
                    break
                raise
            peak = max(peak, max(stats.resident_bytes, stats.physical_bytes, stats.peak_physical_bytes) / 2**20)
            stop = check(pressure())
            if stop:
                break
            try:
                child.wait(timeout=0.12)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(5)
        peak = max(peak, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20)
        level = pressure()
        final = check(level)
        stop = stop or final
        bounds = {} if slot is None else dict(
            minimum_available_gb=slot.minimum_gb, minimum_free_swap_mib=round(slot.minimum_swap_mib, 3),
        )
        report = encode(dict(
            stage=stage, ended=datetime.now(timezone.utc).isoformat(), status=child.returncode, cap_mib=cap,
            elapsed_s=round(monotonic() - started, 3), available_gb=available,
            pressure=level, peak_mib=round(peak, 3), swap_growth_mib=round(growth, 3), stop=stop, **bounds,
        ))
        print(report, flush=True)
        with (OUT / "guard.jsonl").open("a") as stream:
            print(report, file=stream)
    if stop or child.returncode:
        raise SystemExit(75)


def guarded(stage, compact=False):
    OUT.mkdir(parents=True, exist_ok=True)
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(stage, [sys.executable, "-u", *sys.argv], compact)
