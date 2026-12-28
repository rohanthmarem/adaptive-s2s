from __future__ import annotations

import os
import resource
import signal
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, process_time

from guard_spoken_reasoning import usage
from synthesis_focus_slot import Slot

from ..efficient.thread_count import threads


class Access:
    def __init__(self, readable, listings, writable):
        self.root = Path.cwd()
        self.readable = {p.absolute() for p in readable}
        self.listings = {p.absolute() for p in listings}
        self.writable = {p.absolute() for p in writable}

    def allow(self, path):
        self.readable.add(path.absolute())

    def __call__(self, event, args):
        if event in {
            "os.system", "os.fork", "os.exec", "os.posix_spawn", "subprocess.Popen",
            "socket.connect", "socket.getaddrinfo",
        }:
            raise PermissionError("Local single process only")
        if event == "ctypes.dlopen" and args[0] is not None:
            raise PermissionError("No external native libraries")
        if event == "import" and args[0].split(".")[0] in {
            "numpy", "torch", "onnxruntime", "mlx", "faster_whisper", "soundfile", "moonshine_voice", "ctranslate2"
        }:
            raise PermissionError("No numerical or inference runtime")
        if event not in {"open", "os.listdir", "os.scandir"} or not args or isinstance(args[0], int):
            return
        item = Path(os.fsdecode(args[0] or os.curdir)).absolute()
        key = str(item).casefold().replace("-", "").replace("_", "")
        if "hcrc" in key or "maptask" in key:
            raise PermissionError("Excluded corpus")
        if event != "open":
            if any(item.is_relative_to(self.root / k) for k in ("data", "out")) and item not in self.listings:
                raise PermissionError("Unapproved data directory")
            return
        writing = args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
        if writing:
            if item not in self.writable or not args[2] & os.O_EXCL:
                raise PermissionError("Only new census receipts can be written")
        elif item not in self.readable and (
            item.suffix not in {".py", ".pyc"} or any(item.is_relative_to(self.root / k) for k in ("data", "out"))
        ):
            raise PermissionError("Unapproved metadata path")
        if item in self.readable | self.writable and item.resolve() != item:
            raise PermissionError("Unexpected metadata alias")


class Guard:
    def __init__(self, limits, end):
        self.limits = limits
        self.end = end
        self.slot = Slot()
        self.low = float("inf")
        self.first = monotonic()
        self.stable = False
        self.sampling = False
        self.stats = {"observations": 0, "max_growth_mib": 0, "stable_s": 0}

    def sample(self, *_):
        if self.sampling:
            return
        self.sampling = True
        try:
            self.observe()
        finally:
            self.sampling = False

    def observe(self):
        r = self.stats
        current = self.slot.sample()
        outs = self.slot.memory.stats.remaining[3]
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        process = usage(os.getpid())
        peak = max(rss, process.resident_bytes, process.peak_physical_bytes, process.physical_bytes)
        self.low = min(self.low, current.used)
        r["observations"] += 1
        r.setdefault("initial_swapouts", outs)
        r["swapouts"] = outs
        r["pressure"] = current.pressure
        r["process_cpu_s"] = process_time()
        elapsed = monotonic() - self.first
        r["max_interval_s"] = max(r.get("max_interval_s", 0), elapsed - r.get("elapsed_s", 0))
        r["elapsed_s"] = elapsed
        r["max_growth_mib"] = max(r["max_growth_mib"], current.used - self.low)
        r["max_threads"] = max(r.get("max_threads", 0), threads())
        r["peak_mib"] = max(r.get("peak_mib", 0), peak / 2**20)
        r["min_available_gib"] = min(r.get("min_available_gib", current.available), current.available)
        r["min_free_swap_mib"] = min(r.get("min_free_swap_mib", current.free), current.free)
        if not self.stable:
            r["preflight_available_gib"] = r["min_available_gib"]
        limit = self.limits
        if current.available < limit["live_gib" if self.stable else "launch_gib"]:
            raise SystemExit("available_memory")
        if r["pressure"] != limit["pressure"] or r["max_threads"] != 1:
            raise SystemExit("pressure_or_threads")
        if outs != r["initial_swapouts"] or r["max_growth_mib"]:
            raise SystemExit("swap")
        if r["peak_mib"] > limit["cap_mib"]:
            raise SystemExit("memory_cap")
        if (self.end - datetime.now(UTC)).total_seconds() < 3:
            raise SystemExit("deadline")

    def start(self):
        self.first = monotonic()
        self.sample()
        interval = self.limits["period_s"]
        signal.signal(signal.SIGALRM, self.sample)
        signal.setitimer(signal.ITIMER_REAL, interval, interval)
        while self.stats["elapsed_s"] < self.limits["stability_s"]:
            signal.pause()
        self.sample()
        self.stats["stable_s"] = self.stats["elapsed_s"]
        self.stable = True

    def stop(self):
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
        signal.setitimer(signal.ITIMER_REAL, 0)
