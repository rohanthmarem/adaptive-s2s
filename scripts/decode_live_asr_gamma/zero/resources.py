from __future__ import annotations

import os
import re
import resource
import signal
import subprocess
import sys
from contextlib import suppress
from datetime import datetime
from time import monotonic, perf_counter_ns

import decode_live_asr_study as base

from ..empty.design import Guard
from .plan import PREFIX, limits, source, stamp

MODULE = "decode_live_asr_gamma.zero.run"


def counters(stats):
    return (stats.remaining[5] & 0xFFFFFFFF) * resource.getpagesize() / 2**30, stats.remaining[3]


class Preflight(base.Guard):
    def __init__(self, preparing):
        super().__init__()
        self.preparing = preparing
        vm = subprocess.run(
            ["vm_stat"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=3, check=True
        ).stdout
        self.file = int(re.search(r"File-backed pages:\s+(\d+)", vm)[1]) * resource.getpagesize() / 2**30
        self.initial = int(re.search(r"Swapouts:\s+(\d+)", vm)[1])
        self.outs = self.initial
        self.minimum = self.file
        self.stable = self.samples = 0

    def observe(self, peak=0):
        reason = super().observe(peak)
        files, self.outs = counters(self.slot.memory.stats)
        if self.samples == 0:
            self.first = monotonic()
            if abs(files - self.file) > 0.25:
                return "counter_mismatch"
        self.samples += 1
        self.file = files
        self.minimum = min(self.minimum, self.file)
        if reason:
            return reason
        if self.max_level != 1 or self.slot.minimum_gb < 10.6 or self.minimum < 5.3:
            return "insufficient_preflight_headroom"
        if self.outs != self.initial or self.growth > 0 or self.slot.minimum_swap_mib < 800:
            return "swap"
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >= (400 if self.preparing else 2016) * 2**20:
            return "resident_cap"
        return None

    def start(self):
        super().start()
        self.stable = monotonic() - self.first
        limits.check(self.record(), preflight=True)

    def record(self):
        if not self.samples:
            return {}
        return {
            "samples": self.samples, "stable_s": self.stable,
            "initial_swapouts": self.initial, "swapouts": self.outs,
            "pressure": self.max_level, "available_gib": self.slot.minimum_gb,
            "min_free_mib": self.slot.minimum_swap_mib, "growth_mib": self.growth,
            "min_file_backed_gib": self.minimum, "launch_file_backed_gib": self.file,
        }

    def active(self):
        return Guard(self, counters, self.preparing)


def supervise(guard, destination, action, block, arm):
    guard.require()
    env = base.environment() | {
        PREFIX + "PARENT": str(os.getpid()), PREFIX + "RESULT": str(destination),
        "PYTHONPATH": "src:scripts:.", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
    }
    for key in ("MOONSHINE_ORT_SINGLE_THREAD", "ADAPTIVE_ASR_SESSION"):
        env.pop(key, None)
    tree = base.Tree()
    prior = os.times()
    began = stamp()
    start = perf_counter_ns()
    env[PREFIX + "ORIGIN"] = str(start)
    proc = subprocess.Popen(
        [sys.executable, "-B", "-u", "-m", MODULE, action, str(block), arm],
        env=env, stdin=subprocess.DEVNULL, start_new_session=True,
    )
    try:
        while True:
            try:
                proc.wait(timeout=0.04)
            except subprocess.TimeoutExpired:
                try:
                    tree.update(proc.pid)
                except OSError:
                    if proc.poll() is None:
                        raise
            supervisor = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            reason = guard.observe(supervisor + tree.bound)
            if reason or proc.returncode is not None:
                break
    finally:
        if proc.poll() is None or proc.returncode:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=3)
    done = os.times()
    return {
        "block": block, "arm": arm, "start": began, "end": stamp(), "deadline": guard.end.isoformat(),
        "wall_s": (perf_counter_ns() - start) / 1e9,
        "cpu_s": done.children_user + done.children_system - prior.children_user - prior.children_system,
        "stop": reason, "status": proc.returncode, "supervisor_bytes": supervisor,
        **tree.values(), "resource": guard.record(),
    }


def validate(guard, log, path, previous, number):
    limits.check_sequence(previous, log["resource"], number)
    raw = source.read(path)
    peak = log["supervisor_bytes"] + max(
        raw["peak"], log["sum_rss_bytes"], log["sampled_peak_mib"] * 2**20
    )
    if (
        log["stop"] or log["status"] or peak >= guard.cap or log["cpu_s"] <= 0
        or log["processes"] < 1 or min(log["sampled_peak_mib"], log["supervisor_bytes"], raw["peak"]) <= 0
        or not log["sum_rss_bytes"] == sum(log["rss_at_peak_bytes"]) > 0
        or not datetime.fromisoformat(log["start"]) < datetime.fromisoformat(log["end"]) < guard.end
    ):
        raise ValueError("Worker guard rejected receipt")
    log["peak_mib"] = peak / 2**20
    log["worker_sha256"] = source.digest(path)
    return raw
