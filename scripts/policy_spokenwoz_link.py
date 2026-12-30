from __future__ import annotations

import argparse
import ctypes as c
import fcntl
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from scripts import policy_spokenwoz as p87
from scripts import policy_spokenwoz_data as data
from scripts import policy_spokenwoz_link_audit as audit


CONFIG = audit.CONFIG
WORK = audit.WORK
ROOT = Path(CONFIG["receipts"])
STAGES = tuple(CONFIG["stages"])
CHUNKED = ("embed-train", "fit", "embed-held", "predict", "verify")
MAX = CONFIG["cumulative_seconds"]
WINDOW = CONFIG["window_seconds"]
CAP = CONFIG["rss_bytes"]


class Swap(c.Structure):
    _fields_ = [
        ("total", c.c_uint64), ("available", c.c_uint64), ("used", c.c_uint64),
        ("page", c.c_uint32), ("encrypted", c.c_int),
    ]


class Memory(c.Structure):
    _fields_ = [
        ("pages", c.c_uint32 * 4), ("events", c.c_uint64 * 9), ("unused", c.c_uint32 * 2),
        ("compression", c.c_uint64 * 2), ("swapins", c.c_uint64), ("swapouts", c.c_uint64),
        ("tail", c.c_uint64 * 48),
    ]


class Monitor:
    def __init__(self):
        if sys.platform != "darwin":
            raise RuntimeError("P91 requires operator admission on Darwin")
        self.lib = c.CDLL(None)
        self.port = self.lib.mach_host_self()

    def value(self, key, value):
        length = c.c_size_t(c.sizeof(value))
        if self.lib.sysctlbyname(key, c.byref(value), c.byref(length), None, 0) or length.value != c.sizeof(value):
            raise RuntimeError("P91 pressure read failed")
        return value

    def __call__(self):
        vm = Memory()
        n = c.c_uint32(c.sizeof(vm) // 4)
        if self.lib.host_statistics64(self.port, 4, c.byref(vm), c.byref(n)) or n.value < 32:
            raise RuntimeError("P91 swap counter unavailable")
        level = self.value(b"kern.memorystatus_vm_pressure_level", c.c_int()).value
        swap = self.value(b"vm.swapusage", Swap())
        return level, swap.used, vm.swapouts


class Budget:
    def __init__(self, seconds, sample=None, start=None):
        if type(seconds) is not int or not 1 <= seconds <= WINDOW:
            raise ValueError("Invalid time window")
        self.window = seconds
        self.start = time.monotonic() if start is None else start
        self.prior = 0.0
        self.sample = Monitor() if sample is None else sample
        self.low, self.outs, self.last = math.inf, None, -math.inf
        self.samples = 0

    def check(self, force=False):
        now = time.monotonic()
        elapsed = now - self.start
        if not 0 <= elapsed < self.window or not 0 <= self.prior or self.prior + elapsed >= MAX:
            raise TimeoutError("P91 budget")
        peak = p87.peak()
        if not 0 < peak <= CAP:
            raise MemoryError("P91 peak")
        if force or now - self.last >= 0.075:
            pressure, used, outs = self.sample()
            if self.outs is None:
                self.outs = outs
            self.low = min(self.low, used)
            if pressure != 1 or used != self.low or self.outs != outs or min(outs, used) < 0:
                raise RuntimeError("Pressure or swap changed")
            self.samples += 1
            self.last = now
        return {
            "seconds": elapsed, "cumulative": self.prior + elapsed,
            "peak_rss_bytes": peak, "samples": self.samples,
        }

    def remaining(self):
        cost = self.check()
        return min(self.window - cost["seconds"], MAX - cost["cumulative"])


def ledger(directory, binding, prior):
    paths = set(p87.local(directory).iterdir()) if directory.exists() else set()
    index = lost = maximum = 0
    while paths:
        path = directory / f"{index:06d}.start"
        if path not in paths:
            raise ValueError("Noncontiguous attempt journal")
        row = p87.json_object(p87.read(path, 2048))
        if row["binding"] != binding or row["prior"] != prior or not 0 < row["window"] <= WINDOW:
            raise ValueError("Attempt ancestry mismatch")
        paths.remove(path)
        status = path.with_suffix(".cost")
        if status in paths:
            packet = p87.json_object(p87.read(status, 2048))
            if packet["reservation"] != audit.key_of(row):
                raise ValueError("Changed attempt binding")
            cost = packet["cost"]
            if (
                not 0 < cost["seconds"] < row["window"] or cost["samples"] < 1
                or not 0 < cost["peak_rss_bytes"] <= CAP or cost["cumulative"] != prior + cost["seconds"]
            ):
                raise ValueError("Bad resource data")
            prior = cost["cumulative"]
            maximum = max(maximum, cost["peak_rss_bytes"])
            paths.remove(status)
        else:
            prior += row["window"]
            lost += 1
        index += 1
    return prior, index, lost, maximum


def begin(directory, bound, budget):
    budget.prior, index, _, _ = ledger(directory, bound, budget.prior)
    budget.check(force=True)
    mark = directory / f"{index:06d}.start"
    p87.publish(mark, data.canonical({"prior": budget.prior, "binding": bound, "window": budget.window}))
    return mark


def finish(mark, cost):
    row = p87.json_object(p87.read(mark, 2048))
    p87.publish(mark.with_suffix(".cost"), data.canonical({"reservation": audit.key_of(row), "cost": cost}))


def locked(name):
    path = ROOT / (name + ".json")
    raw = p87.committed([path])[str(path)]
    lock = p87.json_object(raw)
    if (
        lock["study"] != "P91" or lock["protocol"] != audit.PROTOCOL
        or set(lock["sources"]) != set(CONFIG["audit_sources" if name == "audit_sources" else "full_sources"])
    ):
        raise ValueError("Invalid P91 sources")
    p87.pin(lock["sources"])
    return data.digest(raw), lock


def registration(stage):
    p87.pin({str(audit.PLAN): audit.PROTOCOL, **audit.SPEC["held"]["P87"]})
    initial, _ = locked("audit_sources")
    full = None
    if stage != "audit":
        full, lock = locked("sources")
        if lock["audit_sources"] != initial:
            raise ValueError("Changed audit code")
    previous, fit = p87.registration()
    records, parents, _ = p87.history("predict", previous)
    identity = {
        "study": "P91", "plan": audit.PROTOCOL, "audit_sources": initial, "P87": parents,
        "train": audit.TRAIN["data"]["sha256"], "validation": audit.TRAIN["development"]["git_blob"],
        "held": audit.FIXED["sha256"], "encoder_environment": audit.key_of(fit["identity"]["environment"]),
    }
    return identity, full, records["freeze"]["result"], fit["identity"]["environment"]


def bind(identity, full, parents):
    return audit.key_of([identity, full, parents])


def receipt(stage):
    return ROOT / (stage + ".json")


def history(stage, identity, full):
    earlier = STAGES[:STAGES.index(stage)]
    blobs = p87.committed([receipt(s) for s in earlier]) if earlier else {}
    parents, records, prior = {}, {}, 0.0
    for name in earlier:
        raw = blobs[str(receipt(name))]
        row = p87.json_object(raw)
        expected = None if name == "audit" else full
        if (
            data.canonical(row) != raw or row["identity"] != identity or row["stage"] != name
            or row["sources"] != expected or row["parents"] != parents
            or row["binding"] != bind(identity, expected, parents) or row["result"].get("paused")
            or row["promotion"] is not False or row["deployment"] is not False
        ):
            raise ValueError("Changed antecedent")
        cost = row["cost"]
        if (
            not 0 < cost["peak_rss_bytes"] <= CAP or not prior < cost["cumulative"] < MAX
            or not 0 <= cost["abandoned"] < cost["windows"]
        ):
            raise ValueError("Invalid cumulative resource record")
        if name == "verify":
            original = records["predict"]["result"]
            if (
                row["result"]["verified"] is not True
                or row["result"]["decisions"] != original["decisions"]
                or row["result"]["rows"] != original["rows"]
                or row["result"]["embeddings"] != records["embed-held"]["result"]["embeddings"]
            ):
                raise ValueError("Verification did not reproduce the sealed forecast")
        prior = cost["cumulative"]
        parents[name] = data.digest(raw)
        records[name] = row
    return records, parents, prior


@dataclass(frozen=True)
class Context:
    stage: str
    binding: str
    records: dict
    environment: dict
    budget: Budget
    limit: int | None

    def result(self, stage):
        return self.records[stage]["result"]


def execute(stage, seconds=880, limit=None):
    if stage not in STAGES or limit is not None and (stage not in CHUNKED or type(limit) is not int or limit < 1):
        raise ValueError("Invalid P91 invocation")
    budget = Budget(seconds)
    budget.check(force=True)
    identity, full, frozen, env = registration(stage)
    records, parents, prior = history(stage, identity, full)
    budget.prior = prior
    bound = bind(identity, full, parents)
    journal = WORK / "runs" / stage
    if stage != "replay":
        if p87.local(receipt(stage)).exists():
            raise FileExistsError("Stage already sealed")
        mark = begin(journal, bound, budget)
    if stage == "audit":
        result = audit.conduct(frozen, budget.check)
    else:
        from scripts import policy_spokenwoz_link_steps as steps

        result = steps.run(Context(stage, bound, records, env, budget, limit))
    cost = budget.check(force=True)
    if stage == "replay":
        if data.canonical(result) != data.canonical(records["score"]["result"]):
            raise ValueError("Grade replay changed")
    else:
        finish(mark, cost)
        total, windows, lost, highest = ledger(journal, bound, prior)
        cost = {"cumulative": total, "windows": windows, "abandoned": lost, "peak_rss_bytes": highest}
        if result.get("paused"):
            return {"stage": stage, **result, "cost": cost}
        packet = {
            "identity": identity, "stage": stage, "parents": parents, "binding": bound, "sources": full,
            "cost": cost, "result": result, "promotion": False, "deployment": False,
        }
        p87.publish(receipt(stage), data.canonical(packet))
    return {"stage": stage, "paused": False, "result_sha256": audit.key_of(result), "cost": cost}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--seconds", type=int, default=880)
    parser.add_argument("--chunks", type=int)
    options = parser.parse_args(argv)
    os.environ.update(p87.ENV)
    os.umask(0o077)
    try:
        lock = p87.local(WORK / ".operator.lock")
        descriptor = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            report = execute(options.stage, options.seconds, options.chunks)
        finally:
            os.close(descriptor)
    except Exception as exc:
        trace, location = exc.__traceback__, None
        while trace:
            name = Path(trace.tb_frame.f_code.co_filename).name
            if name.startswith("policy_spokenwoz"):
                location = [name, trace.tb_lineno]
            trace = trace.tb_next
        error = {"stage": options.stage, "stopped": type(exc).__name__, "location": location}
        print(data.canonical(error).decode(), end="", file=sys.stderr)
        return 1
    print(data.canonical(report).decode(), end="")
    return 3 if report["paused"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
