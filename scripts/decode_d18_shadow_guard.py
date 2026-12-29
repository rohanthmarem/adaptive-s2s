from __future__ import annotations

import ctypes as c
import math
import os
import resource
from typing import NamedTuple

from scripts import decode_d18_guard as base
from scripts.decode_d18_guard import Halt
from scripts.decode_live_asr_gamma.efficient.thread_count import threads

LIMITS = {key: value for key, value in base.LIMITS.items() if key != "file_backed_gib"}
LIMITS.update(free_inactive_gib=[8, 7], free_plus_file_backed_gib=[4.75, 4])


class Reading(NamedTuple):
    free_gib: float
    free_inactive_gib: float
    file_backed_gib: float
    free_swap_mib: float
    used_mib: float
    swapouts: int
    pressure: int
    peak_bytes: int
    thread_count: int

    @property
    def free_plus_file_backed_gib(self):
        return self.free_gib + self.file_backed_gib


class Mac(base.Mac):
    def read(self):
        vm = base.VM()
        count = c.c_uint32(c.sizeof(vm) // 4)
        if self.lib.host_statistics64(self.port, 4, c.byref(vm), c.byref(count)) or count.value < 36:
            raise Halt("host_vm")
        swap = self.value(b"vm.swapusage", base.Swap())
        level = self.value(b"kern.memorystatus_vm_pressure_level", c.c_int())
        if resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss or os.getpriority(os.PRIO_PROCESS, 0) != 19:
            raise Halt("isolation")
        return Reading(
            vm.free * self.page_gib, (vm.free + vm.inactive) * self.page_gib, vm.external * self.page_gib,
            swap.available / 2**20, swap.used / 2**20, vm.swapouts, level.value,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, threads(),
        )


class Guard(base.Guard):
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
        for key in ("free_gib", "free_inactive_gib", "file_backed_gib", "free_plus_file_backed_gib", "free_swap_mib"):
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
        for key in ("free_inactive_gib", "free_plus_file_backed_gib"):
            if getattr(reading, key) < LIMITS[key][int(self.active)]:
                raise Halt(key)
