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

from scripts import policy_apptek_data as data
from scripts import policy_hvb_data as prior
from scripts import policy_spokenwoz as io
from scripts.policy_apptek_data import EXEC, ROOT, canonical, digest, key, require
from scripts.policy_spokenwoz_link import Monitor


WORK = Path(EXEC["work"])
STAGES = tuple(EXEC["stages"])
DOWNLOADS = ("index", "metadata", "signals")
CHUNKED = (*DOWNLOADS, "small", "large")
WINDOW = EXEC["window_seconds"]
CAP = EXEC["rss_mib"] << 20
SOURCES = {
    *(f"scripts/policy_apptek{s}.py" for s in ("", "_data", "_inputs", "_model", "_net", "_score", "_steps")),
    *(f"tests/test_policy_apptek_{s}.py" for s in ("data", "inputs", "model", "net", "pipeline")),
    "scripts/maptask_source.py", "scripts/maptask_download.py",
    "scripts/policy_hvb_data.py", "scripts/policy_hvb_fit.py", "scripts/policy_hvb_views.py",
    "experiments/reasoning/maptask_split.json", "experiments/reasoning/maptask_corpus.json",
    "experiments/reasoning/maptask_provenance.json", "experiments/policy/apptek/plan.json",
    "experiments/policy/hvb/plan.json", "experiments/policy/hvb/census.json",
}


class Budget:
    def __init__(self, seconds, sample=None):
        require(type(seconds) is int and 0 < seconds <= WINDOW, "invalid_window")
        self.start, self.seconds = time.monotonic(), seconds
        self.low, self.outs, self.last, self.samples = math.inf, None, -math.inf, 0
        self.sample = Monitor() if sample is None else sample

    def check(self, force=False):
        now = time.monotonic()
        elapsed = now - self.start
        if not 0 <= elapsed < self.seconds:
            raise TimeoutError("expired_window")
        peak = io.peak()
        if not 0 < peak <= CAP:
            raise MemoryError("peak_rss")
        if force or now - self.last >= .075:
            pressure, used, outs = self.sample()
            if self.outs is None:
                self.outs = outs
            self.low = min(self.low, used)
            if pressure != 1 or used != self.low or outs != self.outs or min(used, outs) < 0:
                raise RuntimeError("admission_changed")
            self.samples += 1
            self.last = now
        return {"seconds": elapsed, "peak_rss_bytes": peak, "samples": self.samples}

    def remaining(self):
        return self.seconds - self.check()["seconds"]


def disk(root):
    total = 0
    for base, folders, files in os.walk(io.local(root), followlinks=False):
        for leaf in folders + files:
            path = io.local(Path(base) / leaf)
            if path.is_file():
                total += path.stat().st_size
            else:
                require(path.is_dir(), "unexpected_local_file")
    require(total <= EXEC["disk_bytes"], "workspace_cap")
    return total


def seal(work, name, value):
    raw = canonical(value)
    path = io.local(work / (name + ".json"))
    if path.exists():
        io.checked(path, digest(raw), len(raw))
    else:
        io.publish(path, raw)
    return digest(raw)


def read_seal(work, name, sha):
    return io.json_object(io.checked(work / (name + ".json"), sha, 64 << 20))


def proof(forecast, verification):
    require(verification.get("verified") is True and forecast["rows"] > 0
            and all(forecast[k] and forecast[k] == verification.get(k)
                    for k in ("rows", "prediction_sha256", "fit_sha256")), "blind_replay")


def claim_score(work, verification, binding):
    require(verification.get("verified") is True, "verification_required")
    proof(verification, verification)
    io.publish(work / "score.reserved", canonical({"binding": binding, "proof": key(verification)}))


def registration():
    path = ROOT / "sources.json"
    raw = io.committed([path])[str(path)]
    spec = io.json_object(raw)
    require(spec["study"] == "P98" and spec["protocol"] == data.PROTOCOL
            and set(spec["sources"]) == SOURCES and spec["sources"][str(ROOT / "plan.json")] == data.PROTOCOL
            and spec["sources"][str(prior.PATH)] == prior.PROTOCOL, "source_lock")
    io.pin({**prior.PLAN["pins"], **prior.PLAN["listener_pins"], **spec["sources"],
            str(ROOT / "plan.json"): data.PROTOCOL, str(prior.PATH): prior.PROTOCOL})
    return {"study": "P98", "sources": digest(raw), "protocol": data.PROTOCOL, "python": list(sys.version_info[:3]),
            "packages": {name: version(name) for name in ("numpy", "scipy", "torch")}}


def p95_exposure():
    path = Path(data.PLAN["prior"]["public_receipt"])
    raw = io.committed([path])[str(path)]
    row = io.json_object(raw)
    require(row["identity"]["study"] == "P95" and row["result"]["blocked"] == ["channel_mapping"], "prior_veto")
    return {"receipt_sha256": digest(raw), "veto": "channel_mapping", "training_rows_reused": 0,
            "prior_seconds_separate": row["cost"]["cumulative"], "prior_peak_rss": row["cost"]["peak_rss_bytes"]}


def journal(path, binding):
    paths = set(io.local(path).iterdir()) if path.exists() else set()
    chain, windows, lost, peak, seconds = binding, 0, 0, 0, 0.0
    while paths:
        marker = path / f"{windows:04d}.start"
        end = marker.with_suffix(".exit")
        require(marker in paths, "missing_window")
        paths.remove(marker)
        record = io.json_object(io.read(marker, 2048))
        require(record["previous"] == chain and record["binding"] == binding and record["index"] == windows
                and 1 <= record["window"] <= WINDOW, "broken_journal")
        windows += 1
        if end not in paths:
            seconds += record["window"]
            lost += 1
            chain = key([record, "abandoned"])
            continue
        paths.remove(end)
        finished = io.json_object(io.read(end, 2048))
        cost = finished["cost"]
        require(finished["reservation"] == key(record) and 0 < cost["peak_rss_bytes"] <= CAP
                and 0 < cost["seconds"] < record["window"] and cost["samples"] > 0, "bad_charge")
        seconds += cost["seconds"]
        peak = max(peak, cost["peak_rss_bytes"])
        chain = key(finished)
    return {"chain": chain, "windows": windows, "interrupted": lost, "seconds": seconds, "peak_rss_bytes": peak}


def receipt(stage):
    return ROOT / (stage + ".json")


def binding(stage, identity, parents):
    return key([stage, identity, parents])


def history(stage, identity):
    names = STAGES[:STAGES.index(stage)]
    blobs = io.committed([receipt(s) for s in names]) if names else {}
    parents, records = {}, {}
    for name in names:
        raw = blobs[str(receipt(name))]
        row = io.json_object(raw)
        bound = binding(name, identity, parents)
        cost = journal(WORK / "runs" / name, bound)
        result = row["result"]
        require(row["stage"] == name and row["binding"] == bound and row["parents"] == parents
                and raw == canonical(row) and row["identity"] == identity and row["cost"] == cost
                and 0 <= cost["interrupted"] < cost["windows"] and row["deployment"] is False
                and row["promotion"] is False and not result.get("blocked") and not result.get("paused"),
                "unsealed_or_blocked_ancestor")
        if name == "verify":
            proof(records["forecast"]["result"], result)
        elif name.startswith("verify-"):
            source = name.removeprefix("verify-")
            field = "inputs_sha256" if source == "inputs" else "features_sha256"
            earlier = "prepare" if source == "inputs" else source
            require(result["verified"] is True and result[field] == records[earlier]["result"][field],
                    "unverified_inputs_or_features")
        parents[name] = digest(raw)
        records[name] = row
    return records, parents


@dataclass(frozen=True)
class Context:
    stage: str
    work: Path
    bound: str
    records: dict
    budget: Budget
    limit: int | None

    def result(self, stage):
        return self.records[stage]["result"]

    def read(self, name, field="artifact_sha256"):
        return read_seal(self.work, name, self.result(name)[field])


def execute(stage, seconds, limit=None):
    require(stage in STAGES and (limit is None or stage in CHUNKED and type(limit) is int and limit > 0), "bad_stage")
    budget = Budget(seconds)
    budget.check(True)
    identity = registration()
    records, parents = history(stage, identity)
    bound = binding(stage, identity, parents)
    directory = WORK / "runs" / stage
    saved = journal(directory, bound)
    if io.local(receipt(stage)).exists() or stage == "score" and io.local(WORK / "score.reserved").exists():
        raise FileExistsError("immutable_stage")
    disk(WORK)
    check = budget.check
    check(True)
    marker = directory / f'{saved["windows"]:04d}.start'
    reservation = {"binding": bound, "previous": saved["chain"], "index": saved["windows"], "window": seconds}
    io.publish(marker, canonical(reservation))
    context = Context(stage, WORK, bound, records, budget, limit)
    from scripts import policy_apptek_steps as steps

    result = steps.run(context)
    if stage == "verify":
        proof(context.result("forecast"), result)
    used = disk(WORK)
    exit_record = {"reservation": key(reservation), "cost": check(True)}
    io.publish(marker.with_suffix(".exit"), canonical(exit_record))
    cost = journal(directory, bound)
    if result.get("paused"):
        return {"stage": stage, "cost": cost, **result}
    row = {"identity": identity, "stage": stage, "binding": bound, "parents": parents, "result": result,
           "cost": cost, "deployment": False, "promotion": False, "local_bytes": used,
           "cumulative_seconds": sum(rec["cost"]["seconds"] for rec in records.values()) + cost["seconds"]}
    check(True)
    io.publish(receipt(stage), canonical(row))
    return {"stage": stage, "paused": False, "blocked": result.get("blocked", []), "cost": cost,
            "receipt_sha256": key(row), "local_bytes": used}


def expired(signum, frame):
    raise TimeoutError("window_ended")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--seconds", required=True, type=int)
    p.add_argument("--chunks", type=int, help="New objects for downloads or new 24-row shards for encoders")
    args = p.parse_args(argv)
    os.environ.update(io.ENV)
    os.umask(0o077)
    try:
        require(1 <= args.seconds <= WINDOW, "bad_window")
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(args.seconds)
        io.local(WORK).mkdir(parents=True, mode=0o700, exist_ok=True)
        fd = os.open(io.local(WORK / ".lock"), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = execute(args.stage, args.seconds, args.chunks)
        finally:
            os.close(fd)
    except Exception as exc:
        trace, at = exc.__traceback__, None
        while trace:
            name = Path(trace.tb_frame.f_code.co_filename).name
            if name.startswith("policy_apptek"):
                at = [name, trace.tb_lineno]
            trace = trace.tb_next
        print(canonical({"stage": args.stage, "stopped": type(exc).__name__, "location": at}).decode(),
              end="", file=sys.stderr)
        return 1
    finally:
        signal.alarm(0)
    print(canonical(result).decode(), end="")
    return 3 if result["paused"] else 4 if result["blocked"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
