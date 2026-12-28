from __future__ import annotations

import ctypes
import os
import re
import resource
import signal
import subprocess
from contextlib import suppress
from datetime import UTC, datetime
from time import monotonic

from guard_spoken_reasoning import THREAD_LIMITS, usage
from synthesis_focus_slot import Slot


class Guard:
    def __init__(self, limits, end, record):
        self.slot = Slot()
        self.spec = limits
        self.end = end
        self.record = record
        self.record.update(samples=0, combined_peak_bytes=0, status_peak_bytes=0)
        self.live = False
        self.low = float("inf")

    def check(self):
        sample = self.slot.sample()
        stats = self.slot.memory.stats
        page_gib = resource.getpagesize() / 2**30
        available = (stats.free + stats.inactive) * page_gib
        backed = (stats.remaining[5] & 0xFFFFFFFF) * page_gib
        outs = stats.remaining[3]
        now = datetime.now(UTC)
        r = self.record
        self.low = min(self.low, sample.used)
        r.setdefault("initial_swapouts", outs)
        r.setdefault("initial_swap_used_mib", sample.used)
        r["samples"] += 1
        r["swapouts"] = outs
        r["max_pressure"] = max(r.get("max_pressure", 0), sample.pressure)
        r["growth_mib"] = max(r.get("growth_mib", 0), sample.used - self.low)
        for name, value in (
            ("min_free_inactive_gib", available), ("min_free_swap_mib", sample.free),
            ("min_file_backed_gib", backed),
        ):
            r[name] = min(r.get(name, value), value)
        r["status_peak_bytes"] = max(r["status_peak_bytes"], resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        r["combined_peak_bytes"] = max(
            r["combined_peak_bytes"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + r["status_peak_bytes"]
        )
        phase = int(self.live)
        if (self.end - now).total_seconds() < 3:
            raise SystemExit("deadline")
        if sample.pressure != 1:
            raise SystemExit("memory_pressure")
        if available < self.spec["free_inactive_gib"][phase]:
            raise SystemExit("free_inactive_floor")
        if backed < self.spec["file_backed_gib"][phase]:
            raise SystemExit("file_backed_floor")
        if sample.free < self.spec["free_swap_mib"]:
            raise SystemExit("free_swap_floor")
        if r["growth_mib"] or outs != r["initial_swapouts"]:
            raise SystemExit("swap_change")
        if r["combined_peak_bytes"] >= self.spec["combined_mib"] * 2**20:
            raise SystemExit("resident_cap")
        return sample.time

    def measure_group(self, proc):
        total = 0
        for pid in self.members(proc.pid):
            try:
                mem = usage(pid)
            except OSError:
                if proc.poll() is None and pid in self.members(proc.pid):
                    raise
            else:
                total += max(mem.resident_bytes, mem.physical_bytes, mem.peak_physical_bytes)
        self.record["status_peak_bytes"] = max(self.record["status_peak_bytes"], total)

    def members(self, group):
        ids = (ctypes.c_int * 64)()
        count = self.slot.memory.lib.proc_listpgrppids(group, ids, ctypes.sizeof(ids))
        if count < 0 or count >= len(ids):
            raise SystemExit("status_group_unavailable")
        return ids[:count]

    def status(self):
        start = monotonic()
        self.check()
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.update(dict.fromkeys(THREAD_LIMITS, "1"))
        proc = subprocess.Popen(
            ["colab-pool", "status"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, start_new_session=True, env=env,
        )
        try:
            while True:
                try:
                    output = proc.communicate(timeout=0.04)[0]
                    break
                except subprocess.TimeoutExpired:
                    self.measure_group(proc)
                    self.check()
                    if monotonic() - start >= 15:
                        raise SystemExit("status_timeout")
        finally:
            if proc.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=2)
            self.record.update(status_exit=proc.returncode, status_wall_s=monotonic() - start)
        self.check()
        match = re.search(r"Memory:\s*([\d.]+) GB available", output)
        if proc.returncode or not match:
            raise SystemExit("status_unavailable")
        self.record["status_available_gb"] = float(match[1])
        if float(match[1]) < self.spec["free_inactive_gib"][0]:
            raise SystemExit("status_headroom")

    def preflight(self):
        self.status()
        start = self.check()

        def tick(*_):
            self.record["stable_s"] = self.check() - start

        prior = signal.signal(signal.SIGALRM, tick)
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.1, 0.1)
            while self.record.get("stable_s", 0) < self.spec["stable_s"]:
                signal.pause()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, prior)
        self.check()
        self.record["preflight"] = self.record.copy()
        self.live = True
