from __future__ import annotations

import ctypes
import json
import os
import resource
import signal
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime

from guard_spoken_reasoning import pressure, usage
from reasoning_direct_store import ROOT, file_hash, read, require, timestamp
from synthesis_focus_guard import swap
from synthesis_focus_slot import MacMemory

REGISTRATION = ROOT / "experiments/reasoning/direct_fifo_probe.json"
START = datetime(2026, 12, 27, 20, 12, 30, tzinfo=UTC)
END = datetime(2026, 12, 27, 20, 19, 30, tzinfo=UTC)
CAP_SECONDS = 75
LIMITS = {
    "combined_mib": 450, "swap_growth_mib": 0, "swapouts": 0, "pressure": 1, "available_gib": 8,
    "free_swap_mib": 850, "file_backed_gib": 5, "stable_s": 5, "wall_s": CAP_SECONDS,
}


def permitted(now):
    return START <= now and (END - now).total_seconds() >= CAP_SECONDS + 3


def safe(values):
    return (values["combined_mib"] <= LIMITS["combined_mib"]
            and values["swap_growth_mib"] == 0 and values["swapouts"] == 0 and values["pressure"] == 1
            and values["available_gib"] >= LIMITS["available_gib"]
            and values["file_backed_gib"] >= LIMITS["file_backed_gib"]
            and values["free_swap_mib"] >= LIMITS["free_swap_mib"])


def members(lib, group):
    pids = (ctypes.c_int * 64)()
    size = lib.proc_listpids(2, group, pids, ctypes.sizeof(pids))
    require(0 <= size < ctypes.sizeof(pids) and pids[-1] == 0, "Cannot bound compiler process group")
    return {pid for pid in pids if pid > 0}


def combined(lib, proc):
    group = members(lib, proc.pid) if proc else set()
    if proc and proc.pid not in group:
        require(proc.poll() is not None, "Worker escaped guard")
    total = 0
    for pid in group | {os.getpid()}:
        try:
            stats = usage(pid)
        except OSError:
            if proc and pid not in members(lib, proc.pid):
                continue
            raise
        total += max(stats.resident_bytes, stats.physical_bytes, stats.peak_physical_bytes)
    return total / 2**20


class Guard:
    def __init__(self):
        self.deadline = time.monotonic() + CAP_SECONDS
        self.memory = MacMemory()
        self.memory.available()
        self.outs = self.memory.stats.remaining[3]
        self.lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        self.low = swap()[0]
        self.extrema = {}
        self.samples = 0

    def check(self, proc=None):
        used, free = swap()
        self.low = min(self.low, used)
        available = self.memory.available()
        external = self.memory.stats.remaining[5] & 0xFFFFFFFF
        current = {
            "combined_mib": combined(self.lib, proc), "swap_growth_mib": used - self.low,
            "swapouts": self.memory.stats.remaining[3] - self.outs, "pressure": pressure(),
            "available_gib": available, "free_swap_mib": free,
            "file_backed_gib": external * resource.getpagesize() / 2**30,
        }
        for key, value in current.items():
            reduce = min if key in ("available_gib", "free_swap_mib", "file_backed_gib") else max
            self.extrema[key] = reduce(self.extrema.get(key, value), value)
        self.samples += 1
        require(safe(current) and time.monotonic() < self.deadline and time.time() < END.timestamp() - 2,
                "FIFO resource or deadline stop")


def probe():
    require(sys.platform == "darwin" and sys.flags.no_site and ROOT == ROOT.cwd(), "Local Python -S only")
    require(permitted(datetime.now(UTC)), "Outside reserved synthetic window")
    os.umask(0o077)
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    guard = Guard()
    log = {"start": timestamp(), "ok": False, "registration_sha256": file_hash(REGISTRATION)}
    with tempfile.TemporaryDirectory(prefix="reasoning-fifo-") as temporary:
        monitor(guard, log, temporary)


def monitor(guard, log, temporary):
    proc = None
    try:
        guard.check()
        config = read(REGISTRATION)
        require(datetime.fromisoformat(config["start_utc"]) == START and datetime.fromisoformat(config["end_utc"]) == END
                and config["limits"] == LIMITS, "Unexpected guard registration")
        for name, expected in config["sources"].items():
            path = (ROOT / name).resolve()
            require(path.parent in (ROOT / "scripts", ROOT / "tests")
                    and path.suffix in (".cpp", ".hpp", ".py") and file_hash(path) == expected,
                    "Probe source changed")
        for _ in range(20):
            time.sleep(0.25)
            guard.check()
        command = [sys.executable, "-B", "-S", "scripts/reasoning_direct_fifo_probe.py"]
        env = {k: os.environ[k] for k in ("HOME", "USER") if k in os.environ}
        env.update(PATH="/usr/bin:/bin", TMPDIR=temporary, REASONING_FIFO_GUARD=str(os.getpid()))
        proc = subprocess.Popen(command, start_new_session=True, stdin=subprocess.DEVNULL, env=env)
        while proc.poll() is None:
            guard.check(proc)
            try:
                proc.wait(timeout=0.025)
            except subprocess.TimeoutExpired:
                pass
        guard.check()
        require(not members(guard.lib, proc.pid) and proc.returncode == 0, "Probe failed or left a child")
        log["ok"] = True
    finally:
        if proc is not None:
            if proc.poll() is None or members(guard.lib, proc.pid):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            proc.wait(timeout=2)
            log["exit"] = proc.returncode
        log.update(end=timestamp(), extrema=guard.extrema, samples=guard.samples)
        print(json.dumps(log, sort_keys=True), flush=True)


if __name__ == "__main__":
    probe()
