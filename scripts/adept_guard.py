import argparse
import ctypes
import fcntl
import hashlib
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
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scripts.adept_inventory import EXP, WORK
from scripts.adept_stage import failure
from scripts.reasoning_direct_store import ROOT, file_hash, read, require, save, timestamp

START = datetime(2026, 12, 28, 4, 31, tzinfo=UTC).timestamp()
STOP = datetime(2026, 12, 28, 4, 36, 35, tzinfo=UTC).timestamp()
MIB = 2**20
STEPS = {"features": ("status", "tests", "heard", "encode"), "choices": ("extract", "decide"), "score": ("score",)}


def check_blob(path, expected):
    raw = path.read_bytes()
    require(hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == expected, "uncommitted_drift")


def frozen(args):
    path = EXP / "runtime.json"
    check_blob(path, args.pin)
    for source, blob in read(path)["sources"].items():
        check_blob(ROOT / source, blob)
    if args.phase != "features":
        check_blob(EXP / "vectors.json", args.vectors)
    if args.phase == "score":
        check_blob(EXP / "decisions.json", args.decisions)


def worker(args, folder):
    require(os.environ.get("ADEPT_PARENT") == str(os.getppid()), "supervisor")
    try:
        frozen(args)
        if args.child == "tests":
            suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_adept*.py")
            result = unittest.TextTestRunner().run(suite)
            require(result.testsRun > 26 and result.wasSuccessful() and not result.skipped, "failed_tests")
            save(folder / "tests.json", {"n": result.testsRun})
        elif args.child in ("heard", "encode"):
            from scripts.adept_transfer import encode, hear

            require(read(folder / "tests.json")["n"] > 26, "missing_tests")
            (hear if args.child == "heard" else encode)()
        else:
            from scripts.adept_score import decide, extract, score

            {"extract": extract, "decide": decide, "score": score}[args.child]()
        return 0
    except Exception as exc:
        trace = exc.__traceback__
        record = failure(exc)
        stack = []
        while trace:
            f = trace.tb_frame
            name = Path(f.f_code.co_filename).name
            if name.startswith("adept_"):
                stack.append([name, trace.tb_lineno])
            trace = trace.tb_next
        save(folder / "failure.json", {"stack": stack, "details": record})
        return 1


def children(group):
    buf = (ctypes.c_int * 128)()
    count = ctypes.CDLL("/usr/lib/libproc.dylib").proc_listpids(2, group, buf, ctypes.sizeof(buf))
    require(0 <= count < ctypes.sizeof(buf) and not buf[-1], "child_count")
    return {p for p in buf if p > 0 and p != group}


def enforce(now, launching, available, level, growth, outs, mib):
    require(START <= now < STOP, "window")
    require(available >= (9 if launching else 5.5), "available")
    require(level == 1, "pressure")
    require(growth <= 0 and outs == 0, "swap")
    require(mib <= 760, "memory")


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
        value = max(stats.resident_bytes, stats.physical_bytes, stats.peak_physical_bytes)
        if pid != os.getpid():
            for child in children(pid):
                for attempt in range(4):
                    try:
                        sub = self.usage(child)
                        value += max(sub.resident_bytes, sub.physical_bytes, sub.peak_physical_bytes)
                        break
                    except OSError:
                        if child not in children(pid):
                            break
                        time.sleep(0.002)
                else:
                    require(child not in children(pid), "child_memory")
        return value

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
        from guard_spoken_reasoning import environment

        env = environment() | {"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
        env.update(ADEPT_PARENT=str(os.getpid()), TMPDIR=str(self.folder))
        cmd = [sys.executable, "-B", "-u", __file__, *sys.argv[1:], "--child", task,
               "--attempt", self.folder.name]
        if task == "status":
            cmd = ["colab-pool", "status"]
        since = time.monotonic()
        while time.monotonic() - since < 5:
            self.check(task, launch=True)
            time.sleep(0.05)
        require(self.stop - time.monotonic() > 20, "remaining_time")
        stage = {"task": task, "preflight": self.check(task, launch=True)}
        self.log["stages"].append(stage)
        stderr = (self.folder / "tests.log").open("xb") if task == "tests" else subprocess.DEVNULL
        try:
            stdout = subprocess.PIPE if task == "status" else subprocess.DEVNULL
            process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                       stdout=stdout, stderr=stderr, start_new_session=True)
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
                require(task != "status" or time.monotonic() - since < 25, "status_timeout")
                try:
                    process.wait(timeout=0.04)
                except subprocess.TimeoutExpired:
                    pass
            if task == "status":
                lines = process.stdout.read().decode().splitlines()
                print(["|".join(s.split("|")[:2]) for s in lines if s.startswith(("  Memory", "  mac ", "  vm "))])
                stage["status_checked"] = bool(lines)
                require(lines, "empty_status")
            stage["status"] = process.returncode
            stage["end"] = self.check(task, child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
            require(process.returncode == 0, "worker_failed")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2)

    def run(self, args):
        try:
            self.check("pin", launch=True)
            frozen(args)
            for task in STEPS[args.phase]:
                self.launch(task)
            self.check("close")
            self.log["ok"] = True
        except Exception as exc:
            self.log["stop"] = failure(exc)["error"]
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
    parser.add_argument("phase", choices=STEPS)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--vectors")
    parser.add_argument("--decisions")
    parser.add_argument("--child")
    parser.add_argument("--attempt")
    args = parser.parse_args()
    require(START <= time.time() < STOP and WORK.resolve() == WORK, "window")
    if args.child:
        require(re.fullmatch(r"\d{8}T\d{12}Z", args.attempt or "") and args.child in STEPS[args.phase], "child")
        return worker(args, WORK / args.attempt)
    with (WORK / "guard.lock").open("ab") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = WORK / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        folder.mkdir()
        return Monitor(folder, args.pin, args.freeze).run(args)


if __name__ == "__main__":
    raise SystemExit(main())
