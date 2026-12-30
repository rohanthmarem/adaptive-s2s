from __future__ import annotations

import argparse
import fcntl
import math
import os
import signal
import sys
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from scripts import policy_hvb_data as data
from scripts import policy_spokenwoz as io
from scripts.policy_spokenwoz_data import canonical, digest
from scripts.policy_spokenwoz_link import Monitor


SPEC = data.PLAN["execution"]
WORK = Path(SPEC["work"])
ROOT = Path(SPEC["receipts"])
STAGES = tuple(SPEC["stages"])
CHUNKED = ("small", "large")
TOTAL = SPEC["seconds"]
WINDOW = SPEC["window_seconds"]
CAP = SPEC["rss_mib"] << 20


class Budget:
    def __init__(self, seconds, sample=None):
        if type(seconds) is not int or not 1 <= seconds <= WINDOW:
            raise ValueError("Invalid stage window")
        self.start = time.monotonic()
        self.window = seconds
        self.sample = Monitor() if sample is None else sample
        self.prior = 0
        self.last = -math.inf
        self.low = math.inf
        self.outs = None
        self.samples = 0

    def check(self, force=False):
        now = time.monotonic()
        elapsed = now - self.start
        if not 0 <= elapsed < self.window or not 0 <= self.prior < TOTAL - elapsed:
            raise TimeoutError("Study limit")
        peak = io.peak()
        if not 0 < peak <= CAP:
            raise MemoryError("Study peak")
        if force or now - self.last >= 0.075:
            pressure, used, outs = self.sample()
            if self.outs is None:
                self.outs = outs
            self.low = min(self.low, used)
            if pressure != 1 or used != self.low or outs != self.outs or min(used, outs) < 0:
                raise RuntimeError("Admission changed")
            self.last = now
            self.samples += 1
        return {
            "seconds": elapsed, "cumulative": self.prior + elapsed,
            "peak_rss_bytes": peak, "samples": self.samples,
        }

    def remaining(self):
        cost = self.check()
        return min(self.window - cost["seconds"], TOTAL - cost["cumulative"])


def disk(work):
    total = 0
    for base, folders, files in os.walk(io.local(work), followlinks=False):
        for name in folders + files:
            path = io.local(Path(base) / name)
            if path.is_file():
                total += path.stat().st_size
            elif not path.is_dir():
                raise ValueError("Unrecognized work product")
    if total >= SPEC["disk_bytes"]:
        raise OSError("Disk ceiling")
    return total


def parsed(path):
    raw = io.read(path, 65536)
    value = io.json_object(raw)
    if canonical(value) != raw:
        raise ValueError("Noncanonical record")
    return value


def ledger(directory, binding, prior):
    paths = set(io.local(directory).iterdir()) if directory.exists() else set()
    total, chain = prior, binding
    lost = windows = highest = extra = 0
    while paths:
        start = directory / f"{windows:04d}.start"
        stop = start.with_suffix(".exit")
        if start not in paths:
            raise ValueError("Missing reservation")
        paths.remove(start)
        record = parsed(start)
        charge, window = record["external_seconds"], record["window"]
        if (record["binding"] != binding or record["index"] != windows or record["previous"] != chain
                or record["prior"] != total or type(charge) is not int or charge < 0
                or type(window) is not int or not 1 <= window <= WINDOW):
            raise ValueError("Invalid reservation")
        total += charge
        extra += charge
        windows += 1
        if stop in paths:
            paths.remove(stop)
            exit_record = parsed(stop)
            cost = exit_record["cost"]
            if (exit_record["reservation"] != data.key(record) or not 0 <= cost["seconds"] < window
                    or cost["cumulative"] != total + cost["seconds"]
                    or not 0 < cost["peak_rss_bytes"] <= CAP or cost["samples"] < 1):
                raise ValueError("Bad charge")
            total = cost["cumulative"]
            highest = max(highest, cost["peak_rss_bytes"])
            chain = data.key(exit_record)
        else:
            total += window
            lost += 1
            chain = data.key([record, "abandoned"])
        if total >= TOTAL:
            raise TimeoutError("Cumulative study budget")
    return {
        "cumulative": total, "windows": windows, "abandoned": lost, "external_seconds": extra,
        "peak_rss_bytes": highest, "chain": chain,
    }


def begin(directory, binding, budget, external):
    if type(external) is not int or external < 0:
        raise ValueError("Invalid prior charge")
    cost = ledger(directory, binding, budget.prior)
    budget.prior = cost["cumulative"] + external
    if budget.prior + budget.window > TOTAL:
        raise TimeoutError("Requested window exceeds remaining charge")
    marker = directory / f'{cost["windows"]:04d}.start'
    reservation = {
        "binding": binding, "index": cost["windows"], "previous": cost["chain"],
        "prior": cost["cumulative"], "external_seconds": external, "window": budget.window,
    }
    io.publish(marker, canonical(reservation))
    return marker


def finish(marker, cost):
    io.publish(marker.with_suffix(".exit"), canonical({"reservation": data.key(parsed(marker)), "cost": cost}))


def lock(name, expected, parent=None):
    path = ROOT / (name + ".json")
    raw = io.committed([path])[str(path)]
    spec = io.json_object(raw)
    if (spec["study"] != "P95" or spec["protocol"] != data.PROTOCOL
            or spec.get("census_sources") != parent or set(spec["sources"]) != set(expected)):
        raise ValueError("Unexpected source registration")
    io.pin(spec["sources"])
    return digest(raw)


def registration(stage):
    io.pin({str(data.PATH): data.PROTOCOL, **data.PLAN["pins"]})
    initial = lock("census_sources", SPEC["sources"])
    identity = {
        "study": "P95", "protocol": data.PROTOCOL, "census_sources": initial,
        "python": list(sys.version_info[:3]), "arrow": version("pyarrow"),
        "source": data.key(data.PLAN["source"]["sha256"]),
    }
    full = None
    if stage != "census":
        io.pin(data.PLAN["listener_pins"])
        full = {
            "seal": lock("sources", SPEC["followon"], initial),
            "environment": {name: version(name) for name in ("numpy", "scipy", "torch")},
        }
    return identity, full


def receipt(stage):
    return ROOT / (stage + ".json")


def proof(forecast, verification):
    if (verification.get("verified") is not True or not forecast.get("rows")
            or forecast["rows"] != verification.get("rows")
            or forecast.get("prediction_sha256") != verification.get("prediction_sha256")
            or forecast.get("fit_sha256") != verification.get("fit_sha256")
            or not forecast.get("fit_sha256") or not forecast.get("prediction_sha256")):
        raise ValueError("Missing blind replay")


def bind(stage, identity, sources, parents):
    return data.key([stage, identity, sources, parents])


def history(stage, identity, full):
    earlier = STAGES[:STAGES.index(stage)]
    blobs = io.committed([receipt(name) for name in earlier]) if earlier else {}
    prior, parents, records = 0, {}, {}
    for name in earlier:
        raw = blobs[str(receipt(name))]
        row = io.json_object(raw)
        sources = None if name == "census" else full
        bound = bind(name, identity, sources, parents)
        result = row["result"]
        cost = ledger(WORK / "runs" / name, bound, prior)
        if (raw != canonical(row) or row["identity"] != identity or row["sources"] != sources
                or row["parents"] != parents or row["stage"] != name or row["binding"] != bound
                or row["cost"] != cost or not 0 < cost["peak_rss_bytes"] <= CAP
                or not prior < cost["cumulative"] < TOTAL or not 0 <= cost["abandoned"] < cost["windows"]
                or row["promotion"] is not False or row["deployment"] is not False
                or result.get("paused") or result.get("blocked")):
            raise ValueError("Invalid or blocked ancestor")
        if name == "verify":
            proof(records["forecast"]["result"], result)
        if name in ("verify-small", "verify-large"):
            listener = records[name.removeprefix("verify-")]["result"]
            if result.get("verified") is not True or result.get("features_sha256") != listener["features_sha256"]:
                raise ValueError("Listener replay failed")
        prior = cost["cumulative"]
        parents[name] = digest(raw)
        records[name] = row
    return records, parents, prior


@dataclass(frozen=True)
class Context:
    stage: str
    work: Path
    bound: str
    records: dict
    budget: Budget
    limit: int | None

    def result(self, name):
        return self.records[name]["result"]


def execute(stage, seconds, external, chunks):
    if stage not in STAGES or chunks is not None and (stage not in CHUNKED or type(chunks) is not int or chunks < 1):
        raise ValueError("Invalid P95 command")
    budget = Budget(seconds)
    budget.check(True)
    identity, full = registration(stage)
    records, parents, prior = history(stage, identity, full)
    bound = bind(stage, identity, full, parents)
    journal = WORK / "runs" / stage
    if io.local(receipt(stage)).exists():
        raise FileExistsError("Stage already sealed")
    if stage == "census" and not journal.exists() and not external:
        raise ValueError("First acquisition charge required")
    disk(WORK)
    budget.prior = prior
    marker = begin(journal, bound, budget, external)
    budget.check(True)
    if stage == "census":
        result = data.inspect(WORK, budget.check).report
    else:
        from scripts import policy_hvb_steps as steps

        result = steps.run(Context(stage, WORK, bound, records, budget, chunks))
    if stage == "verify":
        proof(records["forecast"]["result"], result)
    if stage == "replay":
        if canonical(result) != canonical(records["score"]["result"]):
            raise ValueError("Grade changed on fresh replay")
        result = {"verified": True, "score_sha256": data.key(result)}
    size = disk(WORK)
    finish(marker, budget.check(True))
    cost = ledger(journal, bound, prior)
    if result.get("paused"):
        return {"stage": stage, "cost": cost, **result}
    packet = {
        "identity": identity, "sources": full, "parents": parents, "binding": bound,
        "stage": stage, "cost": cost, "local_bytes": size, "result": result,
        "deployment": False, "promotion": False,
    }
    budget.check(True)
    io.publish(receipt(stage), canonical(packet))
    return {
        "stage": stage, "cost": cost, "paused": False, "blocked": result.get("blocked", []),
        "receipt_sha256": data.key(packet), "local_bytes": size,
    }


def expired(signum, frame):
    raise TimeoutError("Window ended")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--seconds", type=int, required=True, help="Reserved window in seconds, up to 900")
    parser.add_argument("--prior-seconds", type=int, default=0, help="Additional acquisition and external checks")
    parser.add_argument("--chunks", type=int, help="Maximum new 24-row shards for small or large")
    options = parser.parse_args(argv)
    os.environ.update(io.ENV)
    os.umask(0o077)
    try:
        if not 1 <= options.seconds <= WINDOW:
            raise ValueError("Invalid time window")
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(options.seconds)
        lock_file = io.local(WORK / ".operator.lock")
        fd = os.open(lock_file, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            report = execute(options.stage, options.seconds, options.prior_seconds, options.chunks)
        finally:
            os.close(fd)
    except Exception as exc:
        trace, location = exc.__traceback__, None
        while trace:
            name = Path(trace.tb_frame.f_code.co_filename).name
            if name.startswith("policy_hvb"):
                location = [name, trace.tb_lineno]
            trace = trace.tb_next
        print(canonical({"stage": options.stage, "stopped": type(exc).__name__, "location": location}).decode(),
              end="", file=sys.stderr)
        return 1
    finally:
        signal.alarm(0)
    print(canonical(report).decode(), end="")
    return 3 if report["paused"] else 4 if report["blocked"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
