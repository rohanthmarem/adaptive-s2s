from __future__ import annotations

import os
import resource
import signal
import sys
from datetime import UTC, datetime

from synthesis_focus_slot import Slot
from ..efficient.thread_count import threads

START = datetime(2026, 12, 28, 10, 6, tzinfo=UTC)
END = datetime(2026, 12, 28, 10, 8, 30, tzinfo=UTC)
CAP = 180 * 2**20


def require_window():
    if not START <= datetime.now(UTC) < END:
        raise SystemExit("Outside the read-only analysis window")


def reject(event, args):
    if event in {"subprocess.Popen", "os.fork", "os.system", "os.exec", "socket.connect"}:
        raise PermissionError("Offline single process only")
    if event not in ("open", "os.listdir", "os.scandir") or not args or not isinstance(args[0], (str, bytes)):
        return
    path = os.fsdecode(args[0]).lower().replace("-", "").replace("_", "")
    if any(key in path for key in ("hcrc", "maptask", "icsi", "held", ".pcm", ".wav", ".ort")):
        raise PermissionError("Excluded input")


class Guard:
    def __init__(self):
        self.slot = Slot()
        self.count = 0
        self.busy = False
        self.minimum = self.free = float("inf")
        self.max_growth = self.max_pressure = self.peak = 0

    def check(self, *_):
        if self.busy:
            return
        self.busy = True
        try:
            require_window()
            sample = self.slot.sample()
            outs = self.slot.memory.stats.remaining[3]
            if not self.count:
                self.first = sample.time
                self.low = sample.used
                self.initial = outs
            self.count += 1
            self.seconds = sample.time - self.first
            self.minimum = min(self.minimum, sample.available)
            self.free = min(self.free, sample.free)
            self.max_pressure = max(self.max_pressure, sample.pressure)
            self.low = min(self.low, sample.used)
            self.max_growth = max(self.max_growth, sample.used - self.low)
            self.outs = outs
            self.peak = max(self.peak, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if (
                sample.pressure != 1 or self.max_growth or self.outs != self.initial or self.peak >= CAP
                or threads() != 1 or resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            ):
                raise SystemExit("Read-only resource boundary")
        finally:
            self.busy = False

    def start(self):
        if sys.platform != "darwin" or not sys.flags.no_site or not sys.dont_write_bytecode:
            raise SystemExit("Expected isolated macOS stdlib")
        if os.getpriority(os.PRIO_PROCESS, 0) != 19:
            raise SystemExit("Expected low priority")
        self.check()
        signal.signal(signal.SIGALRM, self.check)
        signal.setitimer(signal.ITIMER_REAL, 0.04, 0.04)
        while self.seconds < 10:
            signal.pause()
        self.stable = self.seconds

    def finish(self):
        signal.setitimer(signal.ITIMER_REAL, 0)
        self.check()
        return {
            "samples": self.count, "threads": 1, "pressure": self.max_pressure, "peak_mib": self.peak / 2**20,
            "growth_mib": self.max_growth, "available_gib": self.minimum, "min_free_swap_mib": self.free,
            "initial_swapouts": self.initial, "swapouts": self.outs, "stable_s": self.stable, "elapsed_s": self.seconds,
        }
