from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import resource
import signal
import subprocess
import sys
import time
import unittest
from datetime import UTC, datetime
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.reasoning_direct_store import ROOT, file_hash, read, require, save, timestamp
from scripts.reasoning_styletalk import DESIGN, WORK, train_schema

MIB = 2**20


def verified(pin):
    require(file_hash(DESIGN) == pin, "changed_plan")
    config = read(DESIGN)
    for name, expected in config["file_sha256"].items():
        require(file_hash(ROOT / name) == expected, "changed_source")
    return config


def window(limits):
    return tuple(datetime.fromisoformat(bound).timestamp() for bound in limits["window_utc"])


def enforce(limits, now, launching, available, level, growth, outs, peak):
    start, stop = window(limits)
    require(start <= now < stop, "window")
    require(level == limits["pressure"], "pressure")
    require(available >= limits["minimum_gib"]["launch" if launching else "live"], "available")
    require(growth <= 0 and outs == 0, "swap")
    require(peak <= limits["combined_mib"], "memory")


def code(exc):
    if type(exc) is ValueError and re.fullmatch("[a-z_]{1,48}", str(exc)):
        return str(exc)
    return type(exc).__name__


def worker(folder, config):
    require(os.environ.get("STYLETALK_SCHEMA") == str(os.getppid()), "supervisor")
    start, stop = window(config["schema"])
    require(start <= time.time() < stop, "window")
    try:
        sys.path.insert(0, str(ROOT / "tests"))
        suite = unittest.defaultTestLoader.loadTestsFromName("test_reasoning_styletalk")
        tests = unittest.TextTestRunner().run(suite)
        require(tests.testsRun > 0 and tests.wasSuccessful() and not tests.skipped, "tests")
        save(folder / "tests.json", {"passed": tests.testsRun})
        require(os.environ["STYLETALK_SCHEMA"] == str(os.getppid()) and time.time() < stop, "window")
        save(folder / "schema.json", train_schema(config))
        return 0
    except Exception as exc:
        save(folder / "failure.json", {"utc": timestamp(), "reason": code(exc)})
        return 1


class Guard:
    def __init__(self, config, pin, freeze):
        from guard_spoken_reasoning import pressure, usage
        from synthesis_focus_guard import swap
        from synthesis_focus_slot import MacMemory

        self.host = MacMemory()
        self.host.available()
        self.swap, self.usage, self.pressure = swap, usage, pressure
        self.low = swap()[0]
        self.initial = self.host.stats.remaining[3]
        self.limits = config["schema"]
        self.start = time.monotonic()
        self.stop = self.start + window(self.limits)[1] - time.time()
        self.log = dict(start=timestamp(), pin=pin, freeze=freeze, ok=False, min_gib=1e6,
                        peak_mib=0, growth_mib=0, max_pressure=0, new_swapouts=0, samples=0)

    def peak(self, pid):
        info = self.usage(pid)
        return max(info.resident_bytes, info.physical_bytes, info.peak_physical_bytes)

    def check(self, launch=False, child=0):
        available = self.host.available()
        level = self.pressure()
        used, _ = self.swap()
        self.low = min(self.low, used)
        outs = self.host.stats.remaining[3] - self.initial
        own = max(self.peak(os.getpid()), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        peak = (own + child) / MIB
        log = self.log
        log["samples"] += 1
        log["min_gib"] = min(log["min_gib"], available)
        log["peak_mib"] = max(log["peak_mib"], peak)
        log["max_pressure"] = max(log["max_pressure"], level)
        log["growth_mib"] = max(log["growth_mib"], used - self.low)
        log["new_swapouts"] = outs
        enforce(self.limits, time.time(), launch, available, level, used - self.low, outs, peak)
        require(time.monotonic() < self.stop, "deadline")

    def execute(self, folder):
        from guard_spoken_reasoning import THREAD_LIMITS

        env = {k: os.environ[k] for k in ("LANG", "LC_ALL", "PATH", "TZ") if k in os.environ}
        env.update(dict.fromkeys(THREAD_LIMITS, "1"))
        env.update(STYLETALK_SCHEMA=str(os.getpid()), TMPDIR=str(folder))
        command = [sys.executable, "-B", "-S", "-u", __file__, *sys.argv[1:], "--child", folder.name]
        while time.monotonic() - self.start < self.limits["stable_preflight_seconds"]:
            self.check(launch=True)
            time.sleep(0.05)
        self.check(launch=True)
        require(self.stop - time.monotonic() > 10, "remaining_time")
        with (folder / "tests.log").open("xb") as stderr:
            proc = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=stderr, start_new_session=True)
        try:
            while proc.poll() is None:
                try:
                    child = self.peak(proc.pid)
                except OSError:
                    if proc.poll() is not None:
                        break
                    raise
                self.check(child=child)
                try:
                    proc.wait(timeout=0.025)
                except subprocess.TimeoutExpired:
                    pass
            self.check(child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
            require(proc.returncode == 0, "worker_failed")
            self.log.update(tests=file_hash(folder / "tests.json"), schema=file_hash(folder / "schema.json"))
            self.log["ok"] = True
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=2)

    def run(self, folder):
        try:
            self.execute(folder)
        except Exception as exc:
            self.log["stop"] = code(exc)
        self.log.update(end=timestamp(), seconds=round(time.monotonic() - self.start, 4))
        save(folder / "guard.json", self.log)
        print(folder.name, json.dumps(self.log, sort_keys=True))
        return int(not self.log["ok"])


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--pin", required=True)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--child")
    args = parser.parse_args()
    require(re.fullmatch("[a-f0-9]{40}", args.freeze), "freeze")
    config = verified(args.pin)
    start, stop = window(config["schema"])
    require(start <= time.time() < stop, "window")
    require(WORK.resolve() == WORK, "unsafe_output")
    if args.child:
        require(re.fullmatch(r"\d{8}T\d{12}Z", args.child), "folder")
        return worker(WORK / args.child, config)
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (WORK / "guard.lock").open("ab") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = WORK / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        folder.mkdir()
        return Guard(config, args.pin, args.freeze).run(folder)


if __name__ == "__main__":
    raise SystemExit(main())
