from __future__ import annotations

import ctypes as c
import errno
import hashlib
import os
import re
import resource
import shutil
import signal
import subprocess
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from time import monotonic, monotonic_ns
from typing import NamedTuple

from scripts import decode_d18b_reserved as admission
from scripts import decode_d18b_shutdown as shutdown
from scripts.decode_d18_pilot_guard import require

COMMAND = ("colab-pool", "status")
CLI_SHA = "0c81cdcce45ac137f74a87eb8e4c94e2a9e7722e770b6ca3ade4332c3b3d779e"
LIMIT = 18
PERIOD = 0.04
TASK = 2
BSD = 3
ZOMBIE = 5


class Usage(c.Structure):
    _fields_ = [
        ("uuid", c.c_uint8 * 16), ("counters", c.c_uint64 * 6), ("rss", c.c_uint64),
        ("footprint", c.c_uint64), ("start", c.c_uint64), ("exit", c.c_uint64),
    ]


class Frame(NamedTuple):
    pid: int
    parent: int
    group: int
    born: int
    state: int
    status: int
    rss: int
    threads: int


class ReadError(OSError):
    def __init__(self, code, returned, expected):
        super().__init__(code, "proc_pidinfo")
        self.returned = returned
        self.expected = expected


class Kernel(shutdown.Kernel):
    def __init__(self):
        super().__init__()
        api = c.CDLL(None, use_errno=True)
        self.info = api.proc_pidinfo
        self.info.argtypes = [c.c_int, c.c_int, c.c_uint64, c.c_void_p, c.c_int]
        self.rusage = api.proc_pid_rusage
        self.rusage.argtypes = [c.c_int, c.c_int, c.c_void_p]

    def frame(self, pid, flavor=TASK):
        info = shutdown.ProcessInfo()
        size = c.sizeof(info) if flavor == TASK else shutdown.ProcessInfo.task.offset
        c.set_errno(0)
        copied = self.info(pid, flavor, int(flavor == BSD), c.byref(info), size)
        if copied != size:
            raise ReadError(c.get_errno(), copied, size)
        return Frame(info.pid, info.ppid, info.pgid, info.seconds * 1_000_000 + info.micros,
                     info.state, info.exit, info.task.timing_and_memory[1], info.task.thread_count)

    def usage(self, pid):
        value = Usage()
        c.set_errno(0)
        if self.rusage(pid, 0, c.byref(value)) != 0:
            raise OSError(c.get_errno(), "proc_pid_rusage")
        return {"started": value.start, "exited": value.exit, "rss": value.rss}


def check_executable():
    target = shutil.which(COMMAND[0])
    expected = Path.home() / ".local/bin/colab-pool"
    require(target and Path(target).resolve(strict=True) == expected.resolve(strict=True), "status_path")
    with expected.open("rb") as source:
        require(hashlib.file_digest(source, "sha256").hexdigest() == CLI_SHA, "status_source")


def verify_output(raw, code):
    availability = admission.checks.availability(raw, code)
    lines = raw.decode("utf-8")
    head, middle, tail = lines.partition("\nColab GPU Pool:\n")
    rows, heading, advice = tail.partition("\n\nGuidance: ")
    require(head.startswith("Local Host: ") and "\n  Memory: " in head and "\n  Active compute processes:" in head
            and middle and heading and advice.strip(), "status_structure")
    entries = rows.splitlines()
    require(len(entries) == 2 and len(raw) <= 65536, "status_rows")
    names = set()
    for line in entries:
        fields = [part.strip() for part in line.split("|")]
        require(len(fields) == 4 and fields[1] == "FREE" and fields[2]
                and re.fullmatch(r"\d+\.\d{2} CU \(\d+\.\d{2}/hr\)", fields[3]), "status_row")
        names.add(fields[0])
    require(names == set(availability), "status_accounts")
    return availability


def observation(function, *args):
    try:
        return function(*args)
    except OSError as error:
        return {"errno": error.errno}


def absent(value):
    return value == {"errno": errno.ESRCH}


def confirm(event, root, prior, owner):
    pid = event["pid"]
    bsd, usage = event["bsd"], event["usage"]
    require(event["errno"] == errno.ESRCH and event["returned"] == 0 and event["flavor"] == TASK
            and event["expected"] == c.sizeof(shutdown.ProcessInfo), "status_read_error")
    require(event["root_exit_at_read"] in (None, 0)
            and (event["root_exit_at_read"] is None or event["root_exit"] == 0), "status_exit_changed")
    require(prior is not None and prior.pid == pid and prior.group == root and prior.born > 0
            and prior.rss > 0 and prior.parent == (owner if pid == root else root), "status_unseen")
    if not absent(bsd):
        require(bsd.get("pid") == pid and bsd.get("born") == prior.born and bsd.get("parent") == prior.parent
                and bsd.get("group") == root and bsd.get("state") == ZOMBIE and bsd.get("status") == 0,
                "status_identity")
    if not absent(usage):
        require(0 < usage.get("started", 0) <= usage.get("exited", 0) and usage.get("rss", -1) >= 0,
                "status_live")
    require(absent(event["pgid"]) and absent(event["kill_zero"]), "status_present")
    groups = event["groups"]
    require(len(groups) == 2 and all(isinstance(ids, list) and pid not in ids and set(ids) <= {root}
                                   for ids in groups), "status_membership")
    if pid == root:
        require(event["root_exit"] == 0 and groups == [[], []] and absent(event["group_zero"]),
                "status_root_exit")
    else:
        require(event["root_exit"] in (None, 0), "status_parent_exit")
    return max(prior.rss, usage.get("rss", 0))


class Monitor(admission.Status):
    def __init__(self, supervisor, kernel, process, record):
        super().__init__(supervisor)
        self.kernel = kernel
        self.process = process
        self.root = process.pid
        self.pid = os.getpid()
        self.frames = {}
        self.events = []
        self.retired = set()
        record["status_tree"] = self.tree
        record["status_reads"] = self.events

    def missed(self, pid, error, flavor):
        event = dict(pid=pid, read_ns=monotonic_ns(), flavor=flavor, errno=error.errno, returned=error.returned,
                     expected=error.expected, root_exit_at_read=self.process.poll(), confirmed=False)
        self.events.append(event)
        prior = self.frames.get(pid)
        event["identity_source"] = "observed" if prior else "unavailable"
        bsd = observation(self.kernel.frame, pid, BSD)
        event["bsd"] = bsd._asdict() if isinstance(bsd, Frame) else bsd
        event["usage"] = observation(self.kernel.usage, pid)
        if prior is None and isinstance(bsd, Frame) and event["usage"].get("exited", 0) > 0:
            prior = bsd._replace(rss=event["usage"]["rss"])
            event["identity_source"] = "terminal"
        event["prior"] = prior._asdict() if prior else None
        event["root_exit"] = self.process.poll()
        event["pgid"] = observation(os.getpgid, pid)
        event["kill_zero"] = observation(os.kill, pid, 0)
        event["groups"] = [observation(self.kernel.group, self.root) for _ in range(2)]
        if pid == self.root:
            event["group_zero"] = observation(os.killpg, pid, 0)
        event["confirmation_ns"] = monotonic_ns() - event["read_ns"]
        charge = confirm(event, self.root, prior, self.pid)
        require(event["confirmation_ns"] <= int(PERIOD * 1e9), "status_confirmation_late")
        event.update(confirmed=True, charged_bytes=charge)
        self.retired.add(pid)
        return charge

    def observe(self):
        members = self.kernel.group(self.root)
        require(len(members) == len(set(members)) and not self.retired.intersection(members), "status_reused")
        require(self.root in members or (not members and self.process.poll() == 0), "status_group")
        rss = threads = 0
        for pid in members:
            try:
                current = self.kernel.frame(pid)
            except ReadError as error:
                rss += self.missed(pid, error, TASK)
                continue
            require(current.pid == pid and current.group == self.root and current.born > 0
                    and current.parent == (self.pid if pid == self.root else self.root), "status_owner")
            prior = self.frames.get(pid)
            require(prior is None or current.born == prior.born, "status_reused")
            require(current.rss > 0 and current.threads > 0, "status_counters")
            self.frames[pid] = current if prior is None else current._replace(rss=max(current.rss, prior.rss))
            rss += current.rss
            threads += current.threads
        self.tree["threads"] = max(self.tree["threads"], threads)
        self.tree["processes"] = max(self.tree["processes"], len(members))
        self.sample(peak=rss)


def drain(kernel, journal, account, *, now=monotonic, pause=None):
    wait = pause or Event().wait
    root = journal["root"]
    start = now()
    journal.update(prior=[], late=[], polls=0, empty=0, verified=False)
    while journal["empty"] < 2:
        require(now() - start < shutdown.DRAIN_S, "drain_timeout")
        group = kernel.group(root)
        journal["polls"] += 1
        journal["empty"] = 0 if group else journal["empty"] + 1
        if group:
            journal["late"].append(group)
        account()
        journal["elapsed_ms"] = (now() - start) * 1000
        if group:
            wait(min(shutdown.POLL_S, max(0, shutdown.DRAIN_S - (now() - start))))
    kernel.prove_gone(root)
    kernel.prove_retired(root)
    journal["elapsed_ms"] = (now() - start) * 1000
    require(journal["elapsed_ms"] < 1000 * shutdown.DRAIN_S, "drain_timeout")
    journal["verified"] = True
    require(journal["late"] == [] and journal["polls"] == 2, "late_member")


def cleanup(process, kernel, monitor, record):
    errors = record["status_cleanup_errors"] = []
    journal = record["status_departure"]

    def attempt(step, action):
        try:
            return action()
        except BaseException as error:
            errors.append({"step": step, "errno": getattr(error, "errno", None), **admission.pilot.failure(error)})
            return None

    def stop():
        if process.poll() is None:
            with suppress(ProcessLookupError):
                if os.getpgid(process.pid) == process.pid:
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()

    attempt("stop", stop)
    attempt("reap", lambda: process.wait(timeout=1))
    record["status_exit"] = process.returncode
    attempt("close", process.stdout.close)
    peak = attempt("peak", lambda: resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)

    def account():
        attempt("memory", lambda: monitor.sample(peak=peak or 0))

    attempt("drain", lambda: drain(kernel, journal, account))


def collect(supervisor, record):
    start, cpu = monotonic(), os.times()
    kernel = Kernel()
    process = subprocess.Popen(list(COMMAND), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, start_new_session=True)
    record["status_departure"] = {"root": process.pid}
    monitor = Monitor(supervisor, kernel, process, record)
    try:
        while True:
            tick = monotonic()
            monitor.observe()
            remaining = start + LIMIT - monotonic()
            require(remaining > 0, "status_timeout")
            try:
                raw, _ = process.communicate(timeout=min(remaining, max(0, tick + PERIOD - monotonic())))
                break
            except subprocess.TimeoutExpired:
                continue
    except BaseException as error:
        record["status_fault"] = admission.pilot.failure(error) | {"errno": getattr(error, "errno", None)}
        raise
    finally:
        cleanup(process, kernel, monitor, record)
        done = os.times()
        record["status_cpu_s"] = done.children_user + done.children_system - cpu.children_user - cpu.children_system
        record["status_wall_s"] = monotonic() - start
    record["status_checked_at"] = datetime.now(UTC).isoformat()
    record["status_sha256"] = hashlib.sha256(raw).hexdigest()
    require(not record["status_cleanup_errors"], "status_cleanup")
    require(record["status_wall_s"] <= LIMIT, "status_timeout")
    record["availability"] = verify_output(raw, process.returncode)


def verify(record):
    admission.verify_status(record)
    require(record["status_command"] == list(COMMAND) and record["status_cli_sha256"] == CLI_SHA
            and record["status_cleanup_errors"] == [] and "status_fault" not in record
            and record["status_checked"] is True and record["status_departure"]["root"] > 1
            and record["status_departure"]["verified"] is True and record["status_owner"] > 1
            and admission.checks.fingerprint(record["status_sha256"]), "status_proof")
    seen = set()
    for event in record["status_reads"]:
        charge = confirm(event, record["status_departure"]["root"], Frame(**event["prior"]), record["status_owner"])
        require(event["pid"] not in seen and event["confirmed"] is True
                and event["charged_bytes"] == charge <= record["status_tree"]["peak_bytes"]
                and 0 <= event["confirmation_ns"] <= int(PERIOD * 1e9), "status_departure_proof")
        seen.add(event["pid"])


def check(supervisor, record):
    require(supervisor.guard["launches"] == 0 and "preflight" in supervisor.guard and "status_command" not in record
            and supervisor.guard["reserve"] == admission.reserve.contract(400), "setup_phase")
    check_executable()
    record.update(status_command=list(COMMAND), status_cli_sha256=CLI_SHA, status_owner=os.getpid(),
                  setup_guard=supervisor.guard)
    collect(supervisor, record)
    supervisor.admission()
    supervisor.sample()
    admission.reserve.verify(supervisor.guard, 400, launches=0)
    record["status_checked"] = True
    verify(record)
