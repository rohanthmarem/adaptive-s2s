from __future__ import annotations

import ctypes as c
import hashlib
import os
import re
import resource
import selectors
import subprocess
import sys
from dataclasses import asdict, dataclass
from threading import Event
from time import monotonic

from scripts import decode_d18_supervision as baseline
from scripts.decode_d18_pilot_guard import Refused, require

DRAIN_S = 0.200
POLL_S = 0.010


@dataclass(frozen=True, slots=True)
class Member:
    pid: int
    ppid: int
    pgid: int
    state: int
    rss_bytes: int
    born: int
    command_sha256: str
    kind: str

    def public(self):
        require(all(type(x) is int for x in (self.pid, self.ppid, self.pgid, self.state, self.rss_bytes, self.born))
                and self.kind in ("resource_tracker", "unknown")
                and re.fullmatch("[a-f0-9]{64}", self.command_sha256), "identity")
        data = asdict(self)
        del data["born"]
        return data


def command(raw):
    argc = int.from_bytes(raw[:4], "little")
    require(0 < argc <= 4096 and b"\0" in raw[4:], "argv")
    start = raw.index(b"\0", 4)
    fields = raw[start:].lstrip(b"\0").split(b"\0", argc)
    require(len(fields) == argc + 1, "argv")
    argv = fields[:argc]
    tracker = argc >= 3 and argv[-2] == b"-c" and re.fullmatch(
        rb"from multiprocessing\.resource_tracker import main;main\([0-9]+\)", argv[-1]
    )
    return hashlib.sha256(b"\0".join(argv)).hexdigest(), "resource_tracker" if tracker else "unknown"


class ProcessInfo(c.Structure):
    _fields_ = [
        ("flags", c.c_uint32), ("state", c.c_uint32), ("exit", c.c_uint32),
        ("pid", c.c_uint32), ("ppid", c.c_uint32), ("credentials", c.c_uint32 * 7),
        ("names", c.c_char * 48), ("files", c.c_uint32), ("pgid", c.c_uint32),
        ("job", c.c_uint32 * 4), ("seconds", c.c_uint64), ("micros", c.c_uint64),
        ("task", baseline.TaskInfo),
    ]


class Kernel(baseline.Kernel):
    def identity(self, pid):
        info = ProcessInfo()
        size = c.sizeof(info)
        if self.lib.proc_pidinfo(pid, 2, 0, c.byref(info), size) != size or info.pid != pid:
            raise OSError("proc_pidinfo")
        return info, info.seconds * 1_000_000 + info.micros

    def member(self, pid):
        before, born = self.identity(pid)
        mib = (c.c_int * 3)(1, 49, pid)
        raw = c.create_string_buffer(1 << 20)
        size = c.c_size_t(c.sizeof(raw))
        if self.lib.sysctl(mib, 3, raw, c.byref(size), None, 0) != 0:
            raise OSError("procargs")
        try:
            digest, kind = command(raw[:size.value])
        except Refused:
            raise OSError("procargs") from None
        after, again = self.identity(pid)
        require(born == again and before.pgid == after.pgid, "changed_process")
        return Member(pid, after.ppid, after.pgid, after.state, after.task.timing_and_memory[1], born, digest, kind)

    def prove_gone(self, root):
        require(root > 1, "group")
        try:
            os.killpg(root, 0)
        except ProcessLookupError:
            return
        raise Refused("group_exists")

    def prove_retired(self, pid):
        require(pid > 1, "pid")
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        raise Refused("still_present")


def tracker_pid(modules):
    module = modules.get("multiprocessing.resource_tracker")
    return None if module is None else module._resource_tracker._pid


def witness():
    root = os.getpid()
    kernel = Kernel()
    group = kernel.group(root)
    require(root in group and os.getpgrp() == root, "worker_group")
    return {"handle": tracker_pid(sys.modules), "children": [
        asdict(kernel.member(pid)) for pid in group if pid != root
    ]}


def authorize(root, history, handle):
    require(len(history) <= 1 and (history or handle is None), "unexpected_children")
    for member in history:
        member.public()
        require(member.pid == handle and handle > 1 and handle != root and member.ppid == member.pgid == root
                and member.born > 0 and member.rss_bytes > 0 and member.state in (2, 3)
                and member.kind == "resource_tracker", "unowned")
    return {member.pid: member for member in history}


class Departure:
    def __init__(self, root, receive, journal):
        self.root, self.receive, self.journal = root, receive, journal
        self.history = []

    def __call__(self, kind, data):
        if kind == "complete":
            require("departure" in data, "witness")
            report = data.pop("departure")
            self.history = [Member(**item) for item in report["children"]]
            self.journal["prior"] = [item.public() for item in self.history]
            authorize(self.root, self.history, report["handle"])
        self.receive(kind, data)


def drain(root, kernel, history, sample, journal, *, now=monotonic, wait=None):
    pause = wait or Event().wait
    started = now()
    end = started + DRAIN_S
    journal.update(prior=[item.public() for item in history], late=[], empty=0, polls=0)
    remaining = {item.pid: item for item in history}
    while True:
        require(now() < end, "drain_timeout")
        group = kernel.group(root)
        journal["polls"] += 1
        current = {}
        missing = set()
        for pid in group:
            try:
                item = kernel.member(pid)
            except Refused:
                journal["late"].append({"pid": pid, "kind": "unverified"})
                raise
            except OSError:
                missing.add(pid)
                journal["late"].append({"pid": pid, "kind": "unreadable"})
            else:
                journal["late"].append(item.public())
                current[pid] = item
        require(len(set(group)) == len(group) and set(group) <= remaining.keys(), "new_member")
        for pid, item in current.items():
            prior = remaining[pid]
            require(item.pid == pid and item.born == prior.born and item.command_sha256 == prior.command_sha256
                    and item.kind == prior.kind and item.ppid in (1, root) and item.pgid == root
                    and item.state in (2, 3) and item.rss_bytes > 0, "changed_member")
        if missing:
            require(not kernel.group(root), "unreadable")
        sample(sum(item.rss_bytes for item in current.values()))
        remaining = current
        journal["empty"] = 0 if current else journal["empty"] + 1
        if journal["empty"] == 2:
            kernel.prove_gone(root)
            for item in history:
                kernel.prove_retired(item.pid)
        journal["elapsed_ms"] = (now() - started) * 1000
        require(now() < end, "drain_timeout")
        if journal["empty"] == 2:
            return
        if current:
            pause(min(POLL_S, max(0, end - now())))


class Supervisor(baseline.Supervisor):
    def collect(self, proc, fd, receive):
        journal = {"root": proc.pid}
        self.guard.setdefault("departures", []).append(journal)
        departure = Departure(proc.pid, receive, journal)
        records = baseline.Records(departure)
        with selectors.DefaultSelector() as selector:
            selector.register(fd, selectors.EVENT_READ)
            eof = False
            while True:
                self.sample(proc, active=True)
                pending = max(0, self.last + baseline.PERIOD - monotonic())
                if eof:
                    try:
                        proc.wait(timeout=pending)
                    except subprocess.TimeoutExpired:
                        continue
                    break
                if selector.select(pending):
                    chunk = os.read(fd, 65536)
                    if chunk:
                        records.feed(chunk)
                    else:
                        eof = True
        require(proc.returncode == 0, "child_exit")
        records.finish()
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        drain(proc.pid, Kernel(), departure.history, lambda rss: self.sample(active=True, peak=peak + rss), journal)
