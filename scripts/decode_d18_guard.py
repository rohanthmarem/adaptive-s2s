from __future__ import annotations

import ctypes as c
import math
import os
import resource
import signal
from datetime import UTC, datetime
from time import monotonic, process_time
from typing import NamedTuple

from scripts.decode_live_asr_gamma.efficient.thread_count import threads

LIMITS = {
    "free_inactive_gib": [9.9, 8.9], "file_backed_gib": [5.3, 4], "free_swap_mib": 800,
    "swap_growth_mib": 0, "new_swapouts": 0, "pressure": 1, "cap_mib": 96,
    "threads": 1, "processes": 1, "stable_s": 10, "period_ms": 40, "priority": 19,
}


class Halt(KeyboardInterrupt):
    pass


class VM(c.Structure):
    _fields_ = [
        ("free", c.c_uint32), ("active", c.c_uint32), ("inactive", c.c_uint32), ("wired", c.c_uint32),
        ("lifetime", c.c_uint64 * 9), ("purgeable", c.c_uint32), ("speculative", c.c_uint32),
        ("decompressions", c.c_uint64), ("compressions", c.c_uint64), ("swapins", c.c_uint64),
        ("swapouts", c.c_uint64), ("compressed", c.c_uint32), ("throttled", c.c_uint32),
        ("external", c.c_uint32), ("internal", c.c_uint32), ("unused", c.c_uint64 * 42),
    ]


class Swap(c.Structure):
    _fields_ = [
        ("total", c.c_uint64), ("available", c.c_uint64), ("used", c.c_uint64),
        ("page_size", c.c_uint32), ("encrypted", c.c_int),
    ]


class Reading(NamedTuple):
    free_inactive_gib: float
    file_backed_gib: float
    free_swap_mib: float
    used_mib: float
    swapouts: int
    pressure: int
    peak_bytes: int
    thread_count: int


class Mac:
    def __init__(self):
        self.lib = c.CDLL(None)
        self.port = self.lib.mach_host_self()
        self.page_gib = resource.getpagesize() / 2**30

    def value(self, name, obj):
        size = c.c_size_t(c.sizeof(obj))
        if self.lib.sysctlbyname(name, c.byref(obj), c.byref(size), None, 0) or size.value != c.sizeof(obj):
            raise Halt("sysctl")
        return obj

    def read(self):
        vm = VM()
        count = c.c_uint32(c.sizeof(vm) // 4)
        if self.lib.host_statistics64(self.port, 4, c.byref(vm), c.byref(count)) or count.value < 36:
            raise Halt("host_vm")
        swap = self.value(b"vm.swapusage", Swap())
        level = self.value(b"kern.memorystatus_vm_pressure_level", c.c_int())
        if resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss or os.getpriority(os.PRIO_PROCESS, 0) != 19:
            raise Halt("isolation")
        return Reading(
            (vm.free + vm.inactive) * self.page_gib, vm.external * self.page_gib,
            swap.available / 2**20, swap.used / 2**20, vm.swapouts, level.value,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, threads(),
        )


class Guard:
    def __init__(self, source, end, record):
        self.source, self.end, self.record = source, end, record
        self.first = self.previous = None
        self.active = self.busy = self.stopped = False
        self.low = float("inf")
        self.record.update(samples=0, stable_s=0, growth_mib=0, max_interval_s=0, peak_bytes=0)

    def observe(self, reading, instant):
        if not all(math.isfinite(value) and value >= 0 for value in reading):
            raise Halt("invalid_counter")
        r = self.record
        if self.first is None:
            self.first = self.previous = instant
            r["initial_swapouts"] = reading.swapouts
        r["samples"] += 1
        self.low = min(self.low, reading.used_mib)
        r["growth_mib"] = max(r["growth_mib"], reading.used_mib - self.low)
        r["swapouts"] = reading.swapouts
        r["pressure"] = reading.pressure
        r["threads"] = reading.thread_count
        r["max_interval_s"] = max(r["max_interval_s"], instant - self.previous)
        r["peak_bytes"] = max(r["peak_bytes"], reading.peak_bytes)
        r["wall_s"] = instant - self.first
        self.previous = instant
        for key in ("free_inactive_gib", "file_backed_gib", "free_swap_mib"):
            value = getattr(reading, key)
            r["min_" + key] = min(r.get("min_" + key, value), value)
        if reading.pressure != LIMITS["pressure"] or reading.thread_count != LIMITS["threads"]:
            raise Halt("pressure_or_threads")
        if reading.peak_bytes <= 0 or r["peak_bytes"] >= LIMITS["cap_mib"] * 2**20:
            raise Halt("peak_bytes")
        if r["growth_mib"] or reading.swapouts != r["initial_swapouts"]:
            raise Halt("swap_change")
        if reading.free_swap_mib < LIMITS["free_swap_mib"]:
            raise Halt("free_swap_mib")
        for key in ("free_inactive_gib", "file_backed_gib"):
            if getattr(reading, key) < LIMITS[key][int(self.active)]:
                raise Halt(key)

    def sample(self, *_):
        if self.stopped:
            raise Halt("prior_violation")
        if self.busy:
            return
        self.busy = True
        try:
            if (self.end - datetime.now(UTC)).total_seconds() <= 2:
                raise Halt("deadline")
            self.observe(self.source.read(), monotonic())
            self.record["cpu_s"] = process_time()
        except BaseException:
            self.stopped = True
            raise
        finally:
            self.busy = False

    def start(self):
        self.sample()
        period = LIMITS["period_ms"] / 1000
        signal.signal(signal.SIGALRM, self.sample)
        signal.setitimer(signal.ITIMER_REAL, period, period)
        while self.record["wall_s"] < LIMITS["stable_s"]:
            signal.pause()
        self.sample()
        self.record["stable_s"] = self.record["wall_s"]
        self.record["preflight"] = self.record.copy()
        self.active = True

    def stop(self):
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
        signal.setitimer(signal.ITIMER_REAL, 0)
