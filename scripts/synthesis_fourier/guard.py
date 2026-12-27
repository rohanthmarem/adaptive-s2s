from __future__ import annotations

import ctypes
import json
import os
import resource
import signal
import subprocess
import sys
from contextlib import suppress
from dataclasses import asdict
from datetime import datetime, timezone
from time import monotonic, perf_counter_ns

from scripts.synthesis_fast.guard import ROOT, VM, Darwin, environment

from .study import LIMITS

MODULE = "scripts.synthesis_fourier"


def utc():
    return datetime.now(timezone.utc)


def reason(sample, swapouts, low, peak, launch, backing):
    if sample.pressure != LIMITS["pressure"]:
        return "pressure"
    if sample.swapouts != swapouts:
        return "swapouts"
    if sample.swap_used_mib > low:
        return "swap_growth"
    if peak >= LIMITS["combined_cap_mib"]:
        return "combined_memory"
    prefix = "launch_" if launch else "running_"
    if sample.available_gib < LIMITS[prefix + "available_gib"]:
        return "available"
    if sample.swap_free_mib < LIMITS[prefix + "swap_free_mib"]:
        return "swap_free"
    if launch and backing < LIMITS["launch_file_backed_gib"]:
        return "file_backing"
    return None


class Machine(Darwin):
    def backing(self):
        result = VM()
        count = ctypes.c_uint32(ctypes.sizeof(result) // 4)
        if self.lib.host_statistics64(self.port, 4, ctypes.byref(result), ctypes.byref(count)) or count.value < 38:
            raise OSError("Cannot read VM page counters")
        pages = ctypes.cast(result.other, ctypes.POINTER(ctypes.c_uint32))[2]
        return pages * resource.getpagesize() / 2**30


class Guard:
    def __init__(self, work, start, until):
        if start.tzinfo is None or until.tzinfo is None or not start <= utc() < until:
            raise SystemExit("An active assigned window is required")
        self.started = utc()
        self.start = start
        self.until = until
        self.machine = Machine()
        self.initial = self.machine.sample()
        self.low = self.initial.swap_used_mib
        self.save = work / "guard.json"
        if self.save.exists():
            prior = json.loads(self.save.read_text())
            if prior["halted"] or prior["start"] != start.isoformat() or prior["until"] != until.isoformat():
                raise SystemExit("Stopped or different window")
            self.low = min(self.low, prior["low"])
            if prior["swapouts"] != self.initial.swapouts:
                raise SystemExit("Swapouts between supervised runs")
        self.min_available = self.initial.available_gib
        self.min_backing = float("inf")
        self.min_swap = self.initial.swap_free_mib
        self.peak_rss = self.peak_physical = self.growth = 0
        self.ready = False
        self.measurements = self.launches = 0
        self.history = []
        self.check(launch=True)
        self.store(False)
        home = work / "home"
        home.mkdir(mode=0o700, exist_ok=True)
        self.env = environment(home) | dict(CUDA_VISIBLE_DEVICES="", S2S_FOURIER_PROFILE="0",
                                            FOURIER_PARENT=str(os.getpid()), PYTHONDONTWRITEBYTECODE="1")

    def store(self, halted):
        pending = self.save.with_suffix(".part")
        pending.write_text(json.dumps(dict(
            low=self.low, swapouts=self.initial.swapouts, halted=halted,
            start=self.start.isoformat(), until=self.until.isoformat(),
        )))
        pending.replace(self.save)

    def check(self, peak=0, launch=False):
        self.last = self.machine.sample()
        self.low = min(self.low, self.last.swap_used_mib)
        self.growth = max(self.growth, self.last.swap_used_mib - self.low)
        self.min_available = min(self.min_available, self.last.available_gib)
        self.min_swap = min(self.min_swap, self.last.swap_free_mib)
        self.measurements += 1
        entering = launch or not self.ready
        if entering:
            self.launches += 1
            self.min_backing = min(self.min_backing, self.machine.backing())
        why = reason(self.last, self.initial.swapouts, self.low, peak, entering, self.min_backing)
        if utc() >= self.until:
            why = "deadline"
        if why:
            self.store(True)
            raise SystemExit(f"Guard stopped on {why} at {utc().isoformat()}, {peak:.2f} MiB, {self.last}")

    def command(self, kind, arguments, env=None, capture=False):
        self.check(launch=True)
        started = monotonic()
        if env is not None:
            env = env | dict(SYNTHESIS_FAST_START_NS=str(perf_counter_ns()))
        child = subprocess.Popen(arguments, env=env, start_new_session=True, cwd=ROOT,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.PIPE if capture else None,
                                 text=True)
        rss_peak = physical_peak = 0
        try:
            while child.poll() is None:
                rss, physical = self.machine.memory(child.pid)
                rss_peak, physical_peak = max(rss_peak, rss), max(physical_peak, physical)
                self.peak_rss = max(self.peak_rss, rss)
                self.peak_physical = max(self.peak_physical, physical)
                self.check(max(rss, physical))
                if kind == "pool" and monotonic() - started > 15:
                    raise SystemExit("Pool status timed out")
                try:
                    child.wait(timeout=LIMITS["sample_s"])
                except subprocess.TimeoutExpired:
                    continue
            peaks = sum(resource.getrusage(key).ru_maxrss for key in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
            self.check(peaks / 2**20)
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, arguments)
            return child.stdout.read() if capture else None
        finally:
            if child.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            if child.stdout:
                child.stdout.close()
            self.history.append(dict(kind=kind, wall_s=monotonic() - started, rss_mib=rss_peak, physical_mib=physical_peak))
            if not self.save.exists() or not json.loads(self.save.read_text())["halted"]:
                self.store(False)

    def preflight(self):
        print("Starting", self.started.isoformat(), self.initial, flush=True)
        raw = self.command("counters", ["vm_stat"], capture=True)
        manual_swapouts = int(raw.split("Swapouts:")[1].split(".")[0].strip())
        manual_backing = int(raw.split("File-backed pages:")[1].split(".")[0].strip()) * resource.getpagesize() / 2**30
        if manual_swapouts != self.initial.swapouts or abs(self.machine.backing() - manual_backing) > 0.1:
            raise SystemExit("Incompatible Darwin VM counters")
        status = self.command("pool", ["colab-pool", "status"], capture=True)
        for line in status.splitlines():
            if line.startswith(("  Memory", "  mac ", "  vm ")):
                print("|".join(line.split("|")[:2]), flush=True)
        started = monotonic()
        self.command("stability", ["vm_stat", "-c", str(LIMITS["preflight_s"] + 2), "1"], capture=True)
        self.stability = monotonic() - started
        if self.stability < LIMITS["preflight_s"]:
            raise SystemExit("Preflight too short")
        self.ready = True
        print("Stable", utc().isoformat(), self.last, "file-backed minimum", self.min_backing, flush=True)

    def supervise(self, request):
        if not self.ready:
            raise RuntimeError("Preflight is required")
        kind = json.loads(request.read_text())["kind"]
        self.command(kind, [sys.executable, "-B", "-m", MODULE, "worker", "--job", str(request)], env=self.env)

    def summary(self):
        self.check()
        return dict(
            settings=LIMITS, start=self.started.isoformat(), finish=utc().isoformat(),
            preflight_s=self.stability, elapsed_s=(utc() - self.started).total_seconds(),
            initial=asdict(self.initial), last=asdict(self.last), samples=self.measurements, launch_checks=self.launches,
            swapouts=self.last.swapouts - self.initial.swapouts, max_growth_mib=self.growth, rolling_low_mib=self.low,
            min_launch_file_backed_gib=self.min_backing, min_swap_mib=self.min_swap, min_available_gib=self.min_available,
            sampled_peak_rss_mib=self.peak_rss, peak_physical_mib=self.peak_physical,
            controller_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
            child_peak_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20,
            groups={name: dict(count=len(rows), wall_s=sum(x["wall_s"] for x in rows),
                               peak_rss_mib=max(x["rss_mib"] for x in rows))
                    for name in sorted({x["kind"] for x in self.history})
                    for rows in [[x for x in self.history if x["kind"] == name]]},
        )
