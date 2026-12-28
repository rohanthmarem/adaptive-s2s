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
from urllib.error import HTTPError

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.adept_inventory import DESIGN, WORK, inventory
from scripts.reasoning_direct_store import ROOT, file_hash, read, require, save, timestamp

START = datetime(2026, 12, 28, 4, 22, tzinfo=UTC).timestamp()
STOP = datetime(2026, 12, 28, 4, 25, 55, tzinfo=UTC).timestamp()
MIB = 2**20


def locked(pin):
    require(file_hash(DESIGN) == pin, "changed_design")
    config = read(DESIGN)
    for name, expected in config["file_sha256"].items():
        require(file_hash(ROOT / name) == expected, "changed_dependency")
    return config


def enforce(now, launching, available, level, growth, outs, mib):
    require(START <= now < STOP, "window")
    require(available >= (9 if launching else 5.5), "available")
    require(level == 1, "pressure")
    require(growth <= 0 and outs == 0, "swap")
    require(mib <= 480, "memory")


def safe_error(exc):
    if isinstance(exc, HTTPError):
        return "http_" + str(exc.code)
    if type(exc) is ValueError and re.fullmatch("[a-z_]{1,48}", str(exc)):
        return str(exc)
    return type(exc).__name__


def failure(exc):
    result = {"error": safe_error(exc), "utc": timestamp()}
    frame = exc.__traceback__
    while frame:
        source = frame.tb_frame
        if source.f_code.co_name in ("readings", "public_speech", "expresso", "libri", "iud", "alignment"):
            result["source"] = source.f_code.co_name
        if source.f_code.co_name == "audio" and result["error"] == "wave_length":
            raw = source.f_locals["raw"]
            result["riff_declared_delta"] = int.from_bytes(raw[4:8], "little") + 8 - len(raw)
            offset = raw.find(b"data")
            result["data_declared_delta"] = int.from_bytes(raw[offset + 4:offset + 8], "little") + offset + 8 - len(raw)
            result["data_offset"] = offset
        frame = frame.tb_next
    return result


def worker(step, folder, pin):
    require(os.environ.get("ADEPT_PARENT") == str(os.getppid()), "supervisor")
    require(START <= time.time() < STOP, "window")
    try:
        config = locked(pin)
        if step == "tests":
            suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_adept*.py")
            result = unittest.TextTestRunner(verbosity=1).run(suite)
            require(result.testsRun and result.wasSuccessful() and not result.skipped, "test_failure")
            record = {"tests": result.testsRun}
        else:
            require(read(folder / "tests.json")["tests"] > 0, "tests_required")
            record = inventory(config)
        save(folder / (step + ".json"), record)
        return 0
    except Exception as exc:
        save(folder / (step + "_failure.json"), failure(exc))
        return 1


class Monitor:
    def __init__(self, folder, pin, freeze):
        from guard_spoken_reasoning import pressure, usage
        from synthesis_focus_guard import swap
        from synthesis_focus_slot import MacMemory

        self.host = MacMemory()
        self.host.available()
        self.pressure, self.usage, self.swap = pressure, usage, swap
        self.initial = self.host.stats.remaining[3]
        self.low = swap()[0]
        self.folder = folder
        self.pin = pin
        self.start = time.monotonic()
        self.stop = self.start + STOP - time.time()
        self.trace = (folder / "trace.jsonl").open("x", buffering=1)
        self.log = dict(start=timestamp(), freeze=freeze, design=pin, stages=[], peak_mib=0,
                        min_gib=10**6, min_swap_free_mib=10**6, swapouts=0, max_growth_mib=0, samples=0,
                        max_pressure=0, ok=False)

    def peak(self, pid):
        stats = self.usage(pid)
        return max(stats.resident_bytes, stats.physical_bytes, stats.peak_physical_bytes)

    def check(self, task, launch=False, child=0):
        available = self.host.available()
        level = self.pressure()
        used, free = self.swap()
        self.low = min(self.low, used)
        outs = self.host.stats.remaining[3] - self.initial
        own = max(self.peak(os.getpid()), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        total = (own + child) / MIB
        sample = dict(utc=timestamp(), task=task, launch=launch, available_gib=available, pressure=level,
                      used_mib=used, free_mib=free, swapouts=outs, own_mib=own / MIB, child_mib=child / MIB)
        self.trace.write(json.dumps(sample, sort_keys=True) + "\n")
        log = self.log
        log["samples"] += 1
        log["min_gib"] = min(log["min_gib"], available)
        log["min_swap_free_mib"] = min(log["min_swap_free_mib"], free)
        log["max_growth_mib"] = max(log["max_growth_mib"], used - self.low)
        log["swapouts"] = outs
        log["peak_mib"] = max(log["peak_mib"], total)
        log["max_pressure"] = max(log["max_pressure"], level)
        enforce(time.time(), launch, available, level, used - self.low, outs, total)
        require(time.monotonic() < self.stop, "deadline")
        return sample

    def launch(self, task):
        from guard_spoken_reasoning import THREAD_LIMITS

        env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "TZ") if k in os.environ}
        env.update(dict.fromkeys(THREAD_LIMITS, "1"))
        env.update(ADEPT_PARENT=str(os.getpid()), TMPDIR=str(self.folder))
        cmd = [sys.executable, "-B", "-S", "-u", __file__, *sys.argv[1:], "--child", task,
               "--attempt", self.folder.name]
        since = time.monotonic()
        while time.monotonic() - since < 5:
            self.check(task, launch=True)
            time.sleep(0.05)
        require(self.stop - time.monotonic() > 20, "remaining_time")
        stage = {"task": task, "preflight": self.check(task, launch=True)}
        self.log["stages"].append(stage)
        stderr = (self.folder / "tests.log").open("xb") if task == "tests" else subprocess.DEVNULL
        try:
            process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=stderr, start_new_session=True)
        finally:
            if task == "tests":
                stderr.close()
        try:
            while process.poll() is None:
                try:
                    child = self.peak(process.pid)
                except OSError:
                    if process.poll() is not None:
                        break
                    raise
                self.check(task, child=child)
                try:
                    process.wait(timeout=0.04)
                except subprocess.TimeoutExpired:
                    pass
            stage["status"] = process.returncode
            stage["end"] = self.check(task, child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
            require(process.returncode == 0, "worker_failed")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2)

    def run(self):
        try:
            self.check("pin", launch=True)
            locked(self.pin)
            for task in ("tests", "inventory"):
                self.launch(task)
                self.log[task] = file_hash(self.folder / (task + ".json"))
            self.check("close")
            self.log["ok"] = True
        except Exception as exc:
            self.log["stop"] = safe_error(exc)
        finally:
            self.trace.close()
            self.log.update(end=timestamp(), seconds=round(time.monotonic() - self.start, 4),
                            trace=file_hash(self.folder / "trace.jsonl"))
            save(self.folder / "guard.json", self.log)
            print(self.folder.name, json.dumps(self.log, sort_keys=True), flush=True)
        return int(not self.log["ok"])


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--pin", required=True)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--child", choices=("tests", "inventory"))
    parser.add_argument("--attempt")
    args = parser.parse_args()
    require(re.fullmatch("[0-9a-f]{40}", args.freeze) and re.fullmatch("[0-9a-f]{64}", args.pin), "bad_pin")
    require(START <= time.time() < STOP, "window")
    require(WORK.resolve() == WORK, "output_root")
    if args.child:
        require(re.fullmatch(r"\d{8}T\d{12}Z", args.attempt or ""), "bad_attempt")
        return worker(args.child, WORK / args.attempt, args.pin)
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (WORK / "guard.lock").open("ab") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = WORK / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        folder.mkdir()
        return Monitor(folder, args.pin, args.freeze).run()


if __name__ == "__main__":
    raise SystemExit(main())
