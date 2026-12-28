from __future__ import annotations

import argparse
import fcntl
import os
import resource
import signal
import subprocess
import sys
import time
import unittest
from datetime import UTC, datetime

from guard_spoken_reasoning import environment, preflight, pressure, usage
from reasoning_coverage import STORE, extract, evaluate, fingerprint, predict, protocol, review, selection
from reasoning_coverage_ranges import append
from reasoning_direct_store import ROOT, require, save, timestamp
from synthesis_focus_guard import swap
from synthesis_focus_slot import MacMemory

START = datetime(2026, 12, 28, 2, 10, tzinfo=UTC).timestamp()
END = datetime(2026, 12, 28, 2, 31, 55, tzinfo=UTC).timestamp()
STAGES = {"tests": ("tests",), "review": ("review",), "select": ("select",),
          "predict": ("audio", "recognize"), "score": ("score",)}


def enforce(minimum, free, pressure_level, growth, swapouts, combined, now):
    require(START <= now < END, "Outside the approved window")
    require(minimum >= 8.5 and free >= 800 and pressure_level == 1, "Insufficient headroom")
    require(growth <= 0 and swapouts == 0, "Swap movement")
    require(combined < 1650, "Combined memory limit")


def footprint(pid):
    stats = usage(pid)
    return max(stats.resident_bytes, stats.physical_bytes, stats.peak_physical_bytes)


class Monitor:
    def __init__(self, stage):
        self.host = MacMemory()
        self.host.available()
        self.baseline = self.host.stats.remaining[3]
        self.low, _ = swap()
        self.start = time.monotonic()
        self.deadline = self.start + END - time.time()
        self.stats = {
            "stage": stage, "start": timestamp(), "peak_mib": 0, "free_swap_mib": 10**6,
            "available_gib": 10**6, "pressure": 0, "swapouts": 0, "growth_mib": 0, "ok": False,
        }

    def check(self, child=0):
        stats = self.stats
        used, free = swap()
        self.low = min(self.low, used)
        stats["available_gib"] = min(stats["available_gib"], self.host.available())
        stats["free_swap_mib"] = min(stats["free_swap_mib"], free)
        stats["swapouts"] = self.host.stats.remaining[3] - self.baseline
        stats["growth_mib"] = max(stats["growth_mib"], used - self.low)
        stats["peak_mib"] = max(stats["peak_mib"], (footprint(os.getpid()) + child) / 2**20)
        stats["pressure"] = pressure()
        enforce(stats["available_gib"], stats["free_swap_mib"], stats["pressure"], stats["growth_mib"],
                stats["swapouts"], stats["peak_mib"], time.time())
        require(time.monotonic() < self.deadline, "Slot expired")

    def run(self, step):
        self.check()
        env = environment() | {
            "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
            "COVERAGE_PARENT": str(os.getpid()), "ARROW_NUM_THREADS": "1",
        }
        args = [sys.executable, "-B", "-S", "-u", __file__, *sys.argv[1:], "--child", step]
        proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        try:
            while proc.poll() is None:
                try:
                    memory = footprint(proc.pid)
                except OSError:
                    if proc.poll() is not None:
                        break
                    raise
                self.check(memory)
                try:
                    proc.wait(timeout=0.05)
                except subprocess.TimeoutExpired:
                    pass
            self.check(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
            require(proc.returncode == 0, f"Child failed in {step}")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=2)


def supervise(stage):
    monitor = Monitor(stage)
    try:
        monitor.check()
        require(time.time() + 28 < END, "Too late for stable preflight")
        preflight()
        monitor.check()
        for _ in range(40):
            time.sleep(0.25)
            monitor.check()
        for step in STAGES[stage]:
            monitor.run(step)
        monitor.stats["ok"] = True
    finally:
        monitor.stats.update(ended=timestamp(), seconds=time.monotonic() - monitor.start)
        append(STORE / "guard.jsonl", monitor.stats)
        print(monitor.stats, flush=True)


def child(args):
    require(args.child in STAGES[args.stage] and os.getenv("COVERAGE_PARENT") == str(os.getppid()),
            "Missing supervisor")
    sys.path.extend([str(ROOT / "src"), str(ROOT / ".venv/lib/python3.12/site-packages")])
    plan = protocol()
    if args.child in ("review", "audio", "score", "tests"):
        import pyarrow as pa

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
    if args.child == "tests":
        sys.path.insert(0, str(ROOT / "tests"))
        suite = unittest.defaultTestLoader.loadTestsFromName("test_reasoning_coverage")
        status = unittest.TextTestRunner(verbosity=2).run(suite)
        require(status.wasSuccessful() and not status.skipped and status.testsRun > 0, "Synthetic checks failed")
        save(STORE / f"tests_{fingerprint()}.json", {"tests": status.testsRun, "implementation": fingerprint()})
    else:
        require((STORE / f"tests_{fingerprint()}.json").is_file(), "Test this implementation first")
        if args.child == "review":
            review(plan)
        elif args.child == "select":
            selection(args)
        elif args.child == "audio":
            extract(plan)
        elif args.child == "recognize":
            predict()
        elif args.child == "score":
            evaluate(plan)
    blocked = {"torch", "mlx", "transformers"}
    if args.child != "recognize":
        blocked |= {"ctranslate2", "onnxruntime"}
    require(not blocked.intersection(sys.modules), "Unapproved runtime")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--packet")
    parser.add_argument("--labels")
    parser.add_argument("--same", action="append", default=[])
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    require(sys.platform == "darwin" and sys.flags.no_site and ROOT == ROOT.cwd(), "Use the local Python -S")
    require(START <= time.time() < END, "No clearance outside the approved slot")
    require(bool(args.packet and args.labels) if args.stage == "select" else not (args.packet or args.labels or args.same),
            "Decisions only at masked selection")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if args.child:
        child(args)
    else:
        os.setpriority(os.PRIO_PROCESS, 0, 19)
        STORE.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (STORE / "study.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            supervise(args.stage)


if __name__ == "__main__":
    main()
