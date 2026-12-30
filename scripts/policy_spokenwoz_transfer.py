from __future__ import annotations

import argparse
import fcntl
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from scripts import policy_spokenwoz as p87
from scripts import policy_spokenwoz_data as data
from scripts import policy_spokenwoz_link as p91
from scripts import policy_spokenwoz_transfer_capture as capture
from scripts import policy_spokenwoz_transfer_data as study


ROOT = Path(study.CONFIG["receipts"])
STAGES = tuple(study.CONFIG["stages"])
RESUMABLE = ("fit", "embed", "predict", "verify")


@dataclass(frozen=True)
class Context(p91.Context):
    prior: p91.Context
    reference: dict


def registration(budget):
    p87.pin({str(study.PLAN): study.PROTOCOL, **study.SPEC["pins"]})
    path = ROOT / "sources.json"
    blob = p87.committed([path])[str(path)]
    lock = p87.json_object(blob)
    if (
        lock["protocol"] != study.PROTOCOL or lock["study"] != "P93"
        or set(lock["sources"]) != set(study.SPEC["sources"])
        or (p91.CAP, p91.WINDOW, p91.MAX) != tuple(
            study.CONFIG[k] for k in ("rss_bytes", "window_seconds", "cumulative_seconds")
        )
    ):
        raise ValueError("Invalid P93 source registration")
    p87.pin(lock["sources"])
    upstream, full, _, environment = p91.registration("fit")
    records, parents, _ = p91.history("embed-held", upstream, full)
    if tuple(records) != ("audit", "targets", "embed-train", "fit"):
        raise ValueError("Unpermitted prior stage")
    prior = p91.Context("fit", records["fit"]["binding"], records, environment, budget, None)
    original, reference = p87.registration()
    return {
        "study": "P93", "plan": study.PROTOCOL, "sources": data.digest(blob),
        "linked_training": parents, "prior": original, "environment": study.key(environment),
    }, prior, reference


def verify_join(proof, original, embedding):
    if (
        proof.get("verified") is not True or not original.get("decisions") or not embedding.get("embeddings")
        or not original.get("rows") or set(original.get("panels", {})) != set(study.EVAL)
        or any(proof.get(name) != original[name] for name in ("decisions", "rows", "panels"))
        or proof.get("embeddings") != embedding["embeddings"]
    ):
        raise ValueError("Both held panels must be reproduced before grading")


def receipt(stage):
    return ROOT / (stage + ".json")


def lineage(stage, identity):
    prior = STAGES[:STAGES.index(stage)]
    blobs = p87.committed([receipt(s) for s in prior]) if prior else {}
    parents, records, elapsed = {}, {}, 0.0
    for name in prior:
        raw = blobs[str(receipt(name))]
        row = p87.json_object(raw)
        if (
            data.canonical(row) != raw or row["identity"] != identity or row["stage"] != name
            or row["parents"] != parents or row["binding"] != p87.binding(identity, parents)
            or row["result"].get("paused") or row["promotion"] is not False or row["deployment"] is not False
        ):
            raise ValueError("Invalid P93 ancestor")
        cost = row["cost"]
        if (
            not elapsed < cost["cumulative"] < p91.MAX or not 0 < cost["peak_rss_bytes"] <= p91.CAP
            or not 0 <= cost["abandoned"] < cost["windows"]
        ):
            raise ValueError("Invalid cumulative budget")
        if name == "verify":
            verify_join(row["result"], records["predict"]["result"], records["embed"]["result"])
        records[name] = row
        parents[name] = data.digest(raw)
        elapsed = cost["cumulative"]
    return records, parents, elapsed


def process(ctx):
    if ctx.stage == "bank":
        return study.bank(ctx)
    if ctx.stage == "fit":
        from scripts import policy_spokenwoz_transfer_model as model

        return model.train(ctx, capture.series(ctx))
    if ctx.stage == "freeze":
        return study.freeze(ctx)
    if ctx.stage == "embed":
        return capture.embed(ctx)
    if ctx.stage in ("predict", "verify"):
        return capture.forecast(ctx)
    if ctx.stage not in ("score", "replay"):
        raise ValueError("Unregistered P93 stage")
    verify_join(ctx.result("verify"), ctx.result("predict"), ctx.result("embed"))
    table = capture.joined(ctx)
    from scripts import policy_spokenwoz_transfer_score as scoring

    if ctx.environment["python"] != sys.version or ctx.environment["numpy"] != scoring.np.__version__:
        raise ValueError("Changed evaluation environment")
    return scoring.grade(ctx, table)


def execute(stage, seconds, limit=None):
    if stage not in STAGES or limit is not None and (stage not in RESUMABLE or type(limit) is not int or limit <= 0):
        raise ValueError("Invalid stage or chunk limit")
    budget = p91.Budget(seconds)
    budget.check(force=True)
    identity, prior, reference = registration(budget)
    records, parents, elapsed = lineage(stage, identity)
    bound = p87.binding(identity, parents)
    budget.prior = elapsed
    trail = study.WORK / "runs" / stage
    if stage != "replay":
        if p87.local(receipt(stage)).exists():
            raise FileExistsError("Stage already sealed")
        marker = p91.begin(trail, bound, budget)
    ctx = Context(stage, bound, records, prior.environment, budget, limit, prior, reference)
    budget.check(force=True)
    result = process(ctx)
    cost = budget.check(force=True)
    if stage == "replay":
        if data.canonical(result) != data.canonical(ctx.result("score")):
            raise ValueError("Nonidentical held grade replay")
    else:
        p91.finish(marker, cost)
        total, count, lost, peak = p91.ledger(trail, bound, elapsed)
        cost = {"cumulative": total, "windows": count, "abandoned": lost, "peak_rss_bytes": peak}
        if result.get("paused"):
            return {"stage": stage, **result, "cost": cost}
        record = {
            "stage": stage, "identity": identity, "binding": bound, "parents": parents, "cost": cost,
            "result": result, "promotion": False, "deployment": False,
        }
        p87.publish(receipt(stage), data.canonical(record))
    return {"stage": stage, "paused": False, "result_sha256": study.key(result), "cost": cost}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--chunks", type=int)
    args = parser.parse_args(argv)
    os.environ.update(p87.ENV)
    os.umask(0o077)
    try:
        root = p87.local(study.WORK)
        root.mkdir(parents=True, mode=0o700, exist_ok=True)
        fd = os.open(root / ".operator.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            report = execute(args.stage, args.seconds, args.chunks)
        finally:
            os.close(fd)
    except Exception as exc:
        trace, location = exc.__traceback__, None
        while trace:
            name = Path(trace.tb_frame.f_code.co_filename).name
            if name.startswith("policy_spokenwoz"):
                location = [name, trace.tb_lineno]
            trace = trace.tb_next
        print(data.canonical({
            "stage": args.stage, "stopped": type(exc).__name__, "location": location,
        }).decode(), end="", file=sys.stderr)
        return 1
    print(data.canonical(report).decode(), end="")
    return 3 if report["paused"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
