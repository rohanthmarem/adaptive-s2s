from __future__ import annotations

import argparse
import fcntl
import os
import re
import resource
import subprocess
import sys
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

import decode_live_asr_study as first

from . import cohort
from . import source as s

LIMITS = s.SPEC["preparation"]
MODULE = "decode_live_asr_gamma.efficient.vctk.prepare"
CODE = Path("scripts/decode_live_asr_gamma/efficient/vctk")
PARENT = "VCTK_PREPARATION_PARENT"
SUPERVISION = s.ROOT / "preparation.json"


def slot():
    start, end = map(datetime.fromisoformat, LIMITS["utc"])
    if not start <= datetime.now(UTC) < end:
        raise SystemExit("Outside authorized preparation window")
    return end


def check(memory, free, pressure, peak, growth, swapouts, stable, remaining):
    if memory < LIMITS["available_gib"] or free < LIMITS["swap_free_mib"]:
        return "memory"
    if pressure != LIMITS["pressure"]:
        return "pressure"
    if peak >= LIMITS["max_mib"] - LIMITS["cutoff_margin_mib"]:
        return "peak"
    if growth > LIMITS["swap_growth_mib" if stable else "preflight_growth_mib"]:
        return "growth"
    if swapouts != LIMITS["new_swapouts"]:
        return "swapout"
    if remaining < 3:
        return "deadline"
    return None


class Guard:
    def __init__(self):
        self.end = slot()
        self.slot = first.Slot()
        self.begin = datetime.now(UTC).isoformat()
        self.initial = None
        self.stable = self.samples = self.peak = self.growth = self.pressure = 0
        self.low = float("inf")

    def inspect(self, child=0):
        sample = self.slot.sample()
        self.samples += 1
        self.used = self.slot.memory.stats.remaining[3]
        if self.initial is None:
            self.initial = self.used
        self.low = min(self.low, sample.used)
        self.growth = max(self.growth, sample.used - self.low)
        self.peak = max(self.peak, (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + child) / 2**20)
        self.slot.minimum_gb = min(self.slot.minimum_gb, sample.available)
        self.slot.minimum_swap_mib = min(self.slot.minimum_swap_mib, sample.free)
        self.pressure = max(self.pressure, sample.pressure)
        stop = check(
            sample.available, sample.free, sample.pressure, self.peak, self.growth,
            self.used - self.initial, self.stable, (self.end - datetime.now(UTC)).total_seconds(),
        )
        if stop:
            raise SystemExit("Preparation resource stop " + stop)

    def start(self):
        self.inspect()
        vm = subprocess.check_output(["vm_stat"], text=True, stdin=subprocess.DEVNULL, timeout=3)
        if int(re.search(r"Swapouts:\s+(\d+)", vm)[1]) != self.initial:
            raise SystemExit("Swapout counter mismatch")
        t = monotonic()
        with subprocess.Popen(
            ["vm_stat", "-c", "12", "1"], text=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE
        ) as events:
            try:
                for line in events.stdout:
                    if line.strip() and line.lstrip()[0].isdigit():
                        self.inspect()
                        if monotonic() - t >= LIMITS["stable_s"]:
                            self.stable = monotonic() - t
                            return
            finally:
                if events.poll() is None:
                    events.terminate()
        raise SystemExit("Incomplete preparation preflight")

    def record(self):
        return {
            "start": self.begin, "stop": datetime.now(UTC).isoformat(), "samples": self.samples,
            "stable_s": self.stable, "pressure": self.pressure, "min_available_gib": self.slot.minimum_gb,
            "min_free_mib": self.slot.minimum_swap_mib, "peak_mib": self.peak, "growth_mib": self.growth,
            "initial_swapouts": self.initial, "swapouts": self.used,
        }

    def launch(self, args):
        self.inspect()
        tree = first.Tree()
        env = first.environment() | {
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "", PARENT: str(os.getpid()),
        }
        child = subprocess.Popen(
            [sys.executable, "-B", "-u", "-m", *args],
            stdin=subprocess.DEVNULL, start_new_session=True, env=env,
        )
        try:
            while True:
                try:
                    child.wait(timeout=0.025)
                except subprocess.TimeoutExpired:
                    try:
                        tree.update(child.pid)
                    except OSError:
                        if child.poll() is None:
                            raise
                self.inspect(max(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, tree.bound))
                if child.returncode is not None:
                    break
        finally:
            if child.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, 9)
                child.wait(timeout=3)
        if child.returncode:
            raise SystemExit(f"Guarded process returned {child.returncode}")
        return {"args": args, "status": child.returncode, **tree.values()}


def run(action):
    if action == "extract" and (cohort.PANEL.exists() or SUPERVISION.exists()):
        raise FileExistsError("Refusing to replace a cohort")
    guard = Guard()
    records = []
    try:
        guard.start()
        print("preflight", guard.record(), flush=True)
        code = {str(p): s.digest(p) for p in sorted(CODE.glob("*.py"))}
        records.append(guard.launch(["pytest", "-q", "--disable-warnings", "-p", "no:cacheprovider", str(CODE)]))
        if action == "extract":
            records.append(guard.launch([MODULE, "worker"]))
            s.freeze(SUPERVISION, {
                "guard": guard.record(), "runs": records, "panel": s.digest(cohort.PANEL),
                "code": code,
            })
            verification = guard.launch([MODULE, "verify"])
            s.freeze(s.ROOT / "verified.json", {
                "run": verification, "guard": guard.record(), "preparation": s.digest(SUPERVISION),
            })
        print("guard", guard.record())
    except BaseException as exc:
        receipt = {"time": datetime.now(UTC).isoformat(), "error": str(exc), "runs": records}
        if guard.samples:
            receipt["guard"] = guard.record()
        s.freeze(s.PRIVATE / f"interruption-{os.getpid()}.json", receipt)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("test", "extract", "worker", "verify"))
    action = parser.parse_args().action
    slot()
    os.setpriority(os.PRIO_PROCESS, 0, LIMITS["nice"])
    if action in {"worker", "verify"}:
        if os.environ.get(PARENT) != str(os.getppid()) or os.getpgrp() != os.getpid():
            raise SystemExit("Use the preparation guard")
        if action == "verify":
            from . import study

            study.frozen()
            print("required_seconds", sum(study.budget(i) for i, _ in study.cases()) + 20)
            return
        result = cohort.generate()
        s.freeze(cohort.PANEL, result)
        print("cohort", {k: v for k, v in result.items() if k != "rows"})
    else:
        with first.panel.SEAL.open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(action)


if __name__ == "__main__":
    main()
