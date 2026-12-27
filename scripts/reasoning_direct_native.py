from __future__ import annotations

import argparse
import array
import fcntl
import json
import os
import resource
import select
import signal
import sys
import tempfile
import termios
import time
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from guard_spoken_reasoning import preflight, pressure, usage
from reasoning_direct_records import Journal, LIMIT_S, context
from reasoning_direct_store import (
    OUT, ROOT, Study, file_hash, frozen, parse, protocol, require, timestamp,
)
from synthesis_focus_guard import swap
from synthesis_focus_slot import MacMemory

BINARY_SHA = "6aed1844babede74024debd955d9490ba1cab3fb9555d14133d21739897cb28a"
MIN_RESERVE = LIMIT_S + 3


class Expired(Exception):
    pass


def packet(row):
    require(row["mode"] in ("direct", "native") and row["status"] == "ready", "Missing request")
    ids = row["ids"]
    fields = (row["index"], int(row["mode"] == "direct"), row["prefix"], len(ids), *ids)
    require(all(type(x) is int and 0 <= x < 200058 for x in fields) and 3 <= len(ids) <= 256,
            "Invalid request frame")
    return (" ".join(map(str, fields)) + "\n").encode("ascii")


@contextmanager
def timer(duration, stop=None):
    def alarm(*_):
        if stop is not None:
            stop()
        raise Expired()

    old = signal.signal(signal.SIGALRM, alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, duration)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


class Link:
    def __init__(self, stack, directory):
        base = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=directory)))
        self.stop = None
        self.source, self.target = base / "request", base / "response"
        self.pending, self.send = self.ends(stack, self.source)
        self.receive, self.keepalive = self.ends(stack, self.target)
        require(os.write(self.send, b"\n") == 1, "Startup signal failure")

    @staticmethod
    def ends(stack, path):
        os.mkfifo(path, 0o600)
        read_fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        stack.callback(os.close, read_fd)
        write_fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
        stack.callback(os.close, write_fd)
        return read_fd, write_fd

    def ready(self):
        remaining = array.array("i", [0])
        fcntl.ioctl(self.pending, termios.FIONREAD, remaining, True)
        return remaining[0] == 0

    def startup(self, check, budget):
        with timer(budget):
            while not self.ready():
                check()
                select.select([self.receive], [], [], 0.05)
            check()

    def exchange(self, row, check):
        message = packet(row)
        require(self.ready() and not select.select([self.receive], [], [], 0)[0], "Stale decoder data")
        data = bytearray()
        start = time.monotonic()
        with timer(LIMIT_S, self.stop):
            require(os.write(self.send, message) == len(message), "Partial request")
            while not data.endswith(b"\n"):
                if select.select([self.receive], [], [], 0.08)[0]:
                    block = os.read(self.receive, 65536)
                    require(block and len(data) + len(block) <= 65536, "Invalid response framing")
                    data.extend(block)
                if not data.endswith(b"\n"):
                    check()
            elapsed = time.monotonic() - start
        if elapsed > LIMIT_S:
            raise Expired()
        require(data.count(b"\n") == 1 and self.ready(), "Multiple or incomplete responses")
        return parse(bytes(data)), elapsed


def execute_one(journal, row, link, check):
    index = row["index"]
    journal.start(index)
    if row["status"] != "ready":
        journal.finish(index, row["status"], 0)
        return True
    try:
        result, elapsed = link.exchange(row, check)
    except Expired:
        journal.finish(index, "timeout", LIMIT_S)
        return False
    journal.finish(index, result["status"], elapsed, result)
    return True


def runtime():
    from build_decode_native import BINARY, LIBRARIES, file_sha256
    from inkling_decode import ADAPTER, Q2, RELEASE, SERVER

    spec = protocol()["inference"]
    frozen("scripts/decode_native.cpp", "scripts/decode_native_gate.hpp", "scripts/benchmark_decode_native.py")
    require(RELEASE == spec["llama_cpp"] and file_hash(BINARY) == BINARY_SHA, "Native binary drift")
    for name, checksum in LIBRARIES.items():
        runtime_path = SERVER.parent / f"lib{name}.1.dylib"
        require(runtime_path.samefile(SERVER.parent / f"lib{name}.dylib")
                and file_hash(runtime_path) == checksum, "Native library drift")
    require(file_sha256(ADAPTER) == spec["lora_sha256"] and file_sha256(Q2) == spec["model_sha256"],
            "Model or adapter changed")
    return BINARY, Q2, ADAPTER


def isolated(runtime_paths, link):
    return [
        "/usr/bin/env", "-i", "PATH=/usr/bin:/bin", "OMP_NUM_THREADS=1",
        "VECLIB_MAXIMUM_THREADS=1", "GGML_NO_BACKTRACE=1",
        *(f"{k}={os.environ[k]}" for k in ("HOME", "TMPDIR", "USER") if k in os.environ),
        *runtime_paths, link.source, link.target,
    ]


class Monitor:
    def __init__(self, end, headroom=None):
        self.end = end
        self.headroom = headroom
        self.low, self.free = swap()
        self.memory = MacMemory()
        self.memory.available()
        self.initial_outs = self.memory.stats.remaining[3]
        self.last = 0
        self.previous = 0
        self.record = {
            "start": timestamp(), "max_mib": 0, "min_swap_free_mib": self.free, "max_swap_growth_mib": 0,
            "max_pressure": 0, "swapouts": 0, "min_free_pct": 100, "ok": False, "startup_s": [],
        }

    def check(self, proc=None, launching=False):
        from inkling_decode import check_sample, memory_sample

        used, free = swap()
        self.low = min(self.low, used)
        self.memory.available()
        record = self.record
        record["max_pressure"] = max(record["max_pressure"], pressure())
        record["max_swap_growth_mib"] = max(record["max_swap_growth_mib"], used - self.low)
        record["min_swap_free_mib"] = min(record["min_swap_free_mib"], free)
        record["swapouts"] = max(record["swapouts"], self.memory.stats.remaining[3] - self.initial_outs)
        if proc is not None:
            require(proc.poll() is None, "Native process exited early")
            stats = usage(proc.pid)
            high = max(stats.resident_bytes, stats.physical_bytes, stats.peak_physical_bytes)
            record["max_mib"] = max(record["max_mib"], high / 2**20)
        require(
            time.monotonic() < self.end - 1.0 and record["max_pressure"] == 1
            and record["max_swap_growth_mib"] <= 8 and record["min_swap_free_mib"] >= 800
            and not record["swapouts"] and record["max_mib"] < 12288, "Native resource or window stop",
        )
        if self.headroom is not None:
            self.headroom.check(record, self.memory.stats, free, proc, launching)
        elif launching or time.monotonic() - self.last >= 1.0:
            sample = memory_sample()
            check_sample(sample, self.low, self.previous)
            self.previous = sample["free_pct"]
            record["min_free_pct"] = min(record["min_free_pct"], self.previous)
            require(not launching or self.previous >= 58, "Insufficient launch headroom")
            self.last = time.monotonic()


def stable(watch):
    for step in range(25):
        if step:
            time.sleep(0.25)
        watch.check(launching=watch.headroom is not None or step == 0)
        require(not watch.record["max_swap_growth_mib"], "Unstable swap before native launch")


def run(study, phase, end, headroom=None):
    from decode_release_guard import competing
    from local_gpu import local_server

    _, identity = context(study, phase)
    rows = study.load(phase + "_plan", (phase + "_asr",))
    journal = Journal(study.root / phase / "rows", identity, rows)
    index = len(journal.replay(recover=True))
    if index == len(rows):
        print({"complete": index})
        return
    require(end - time.monotonic() > 50, "Insufficient window for initialization")
    preflight()
    require(not competing(), "Conflicting model process")
    watch = Monitor(end, headroom)
    log = watch.record
    log.update(start_index=index, phase=phase, context=identity, binary_sha256=BINARY_SHA)
    try:
        stable(watch)
        paths = runtime()
        while index < len(rows) and end - time.monotonic() > MIN_RESERVE + 10:
            if headroom is not None and headroom.children:
                stable(watch)
            watch.check(launching=True)
            if headroom is not None:
                require(not log["max_swap_growth_mib"], "Unstable swap before process start")
            with ExitStack() as stack:
                link = Link(stack, study.root)
                start = time.monotonic()
                proc = stack.enter_context(local_server(isolated(paths, link), Path(os.devnull)))
                if headroom is not None:
                    headroom.children.append(proc)
                    headroom.last = None
                link.stop = proc.kill

                def check():
                    watch.check(proc)

                link.startup(check, min(45, end - start - MIN_RESERVE))
                log["startup_s"].append(time.monotonic() - start)
                while index < len(rows) and end - time.monotonic() > MIN_RESERVE:
                    check()
                    keep = execute_one(journal, rows[index], link, check)
                    index += 1
                    if not keep:
                        proc.kill()
                        break
        log["ok"] = index == len(rows)
    finally:
        if headroom is not None:
            headroom.finish(log)
        log.update(end=timestamp(), stop_index=index, requests=len(rows))
        with (study.root / "native_runs.jsonl").open("a") as stream:
            print(json.dumps(log), file=stream)
        print(json.dumps(log), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=("dev", "blind"))
    parser.add_argument("--until", required=True, type=datetime.fromisoformat)
    parser.add_argument("--dev-headroom", action="store_true")
    args = parser.parse_args()
    require(sys.platform == "darwin" and sys.flags.no_site and ROOT == ROOT.cwd(), "Use local Python -S")
    require(args.until.tzinfo == UTC and args.until > datetime.now(UTC), "Need an approved UTC deadline")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    study = Study()
    headroom = None
    try:
        with (OUT / "study.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.dev_headroom:
                from reasoning_direct_headroom import authorize
                headroom = authorize(study, args.phase, args.until)
            run(study, args.phase, time.monotonic() + args.until.timestamp() - time.time(), headroom)
    finally:
        if headroom is not None:
            headroom.confirm_release(study)


if __name__ == "__main__":
    main()
