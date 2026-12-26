from __future__ import annotations

import argparse
import ctypes
import os
import resource
import subprocess
import sys
from dataclasses import dataclass
from time import monotonic

from guard_spoken_reasoning import pressure
from synthesis_focus_guard import swap

MIN_GB = 7.2
MIN_SWAP_MIB = 1000
RUNNING_MIN_GB = 6.7
RUNNING_MIN_SWAP_MIB = 900
MAX_RSS_MIB = 755
STABLE_SECONDS = 10


class VM(ctypes.Structure):
    _fields_ = [
        ("free", ctypes.c_uint32), ("active", ctypes.c_uint32),
        ("inactive", ctypes.c_uint32), ("wired", ctypes.c_uint32),
        ("lifetime", ctypes.c_uint64 * 9), ("purgeable", ctypes.c_uint32),
        ("speculative", ctypes.c_uint32), ("remaining", ctypes.c_uint64 * 48),
    ]


class MacMemory:
    def __init__(self):
        if sys.platform != "darwin":
            raise RuntimeError("The CPU focus slot requires macOS")
        self.lib = ctypes.CDLL(None)
        self.port = self.lib.mach_host_self()
        self.stats = VM()

    def available(self):
        count = ctypes.c_uint32(ctypes.sizeof(VM) // 4)
        if self.lib.host_statistics64(self.port, 4, ctypes.byref(self.stats), ctypes.byref(count)) or count.value < 24:
            raise OSError("Cannot read host VM statistics")
        pages = self.stats.free + self.stats.inactive + self.stats.purgeable
        return pages * resource.getpagesize() / 2**30


@dataclass(frozen=True)
class Sample:
    time: float
    available: float
    pressure: int
    used: float
    free: float

    def safe(self):
        return self.available >= MIN_GB and self.free >= MIN_SWAP_MIB and self.pressure in (1, 2)


class Stability:
    def __init__(self):
        self.since = None
        self.previous = None

    def ready(self, current):
        if not current.safe():
            self.since = None
        elif self.since is None or current.used > self.previous:
            self.since = current.time
        self.previous = current.used
        return self.since is not None and current.time - self.since >= STABLE_SECONDS


class Slot:
    def __init__(self):
        self.memory = MacMemory()
        self.minimum_gb = float("inf")
        self.minimum_swap_mib = float("inf")

    def sample(self):
        return Sample(monotonic(), self.memory.available(), pressure(), *swap())

    def check(self, free):
        available = self.memory.available()
        self.minimum_gb = min(self.minimum_gb, available)
        self.minimum_swap_mib = min(self.minimum_swap_mib, free)
        if available < RUNNING_MIN_GB:
            return "available_memory"
        if free < RUNNING_MIN_SWAP_MIB:
            return "free_swap"
        return None

    def wait(self, seconds):
        stable = Stability()
        first = self.sample()
        stable.ready(first)
        print("initial", first, flush=True)
        with subprocess.Popen(
            ["vm_stat", "-c", str(seconds + 1), "1"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True,
        ) as events:
            try:
                for line in events.stdout:
                    if not line.strip() or not line.lstrip()[0].isdigit():
                        continue
                    current = self.sample()
                    if stable.ready(current):
                        print("stable", current, flush=True)
                        return current
                    if current.time - first.time >= seconds:
                        break
            finally:
                if events.poll() is None:
                    events.terminate()
        raise SystemExit(f"No stable CPU window after {seconds}s, last sample {self.sample()}")

    def start(self):
        from synthesis_focus_guard import preflight

        preflight(MIN_GB)
        if not self.sample().safe():
            raise SystemExit("Insufficient memory or free swap before launch")
        current = self.wait(STABLE_SECONDS + 2)
        return current.used, current.available, MAX_RSS_MIB


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, required=True)
    args = parser.parse_args()
    if args.seconds < STABLE_SECONDS:
        parser.error("The readiness window must cover ten seconds")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    Slot().wait(args.seconds)
