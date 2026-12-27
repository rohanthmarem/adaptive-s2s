import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from math import ceil
from pathlib import Path
from random import Random

from scripts import policy_confidence_ledger as ledger
from scripts import policy_confidence_metrics as metrics
from scripts import policy_confidence_panel as panel
from scripts import policy_confidence_score as prior
from scripts import policy_selective_dev as dev
from scripts import policy_selective_metrics as selective

RESULT = dev.ROOT / "held.json"
POLICIES = ("baseline", "old", "first", "asr", "fusion")
COMPARISONS = ("first", "old", "baseline")


def protection():
    flag = panel.read(panel.ROOT / "masked_hazard.json")
    join = panel.read(panel.ROOT / "hazard_join.json")
    panel.checked(prior.GRADES, join["grades"])
    panel.checked(panel.ROOT / "masked_hazard.json", join["masked_flag"])
    if len(join["matches"]) != 1:
        raise ValueError("Protected key is not unique")
    match = join["matches"][0]
    if match != {
        "arm": "factual", "primary": True, "gate_applied": True,
        "accepted": False, "key": match["key"],
    } or panel.read(prior.GRADES)["codes"][flag["id"]] != "I":
        raise ValueError("Changed protected decision")
    return match["key"]


def _unprotected_predictions(db, jobs, wanted, protected):
    identities = [panel.digest(panel.packed(job.identity())) for job in jobs]
    blocked = [i for i, job in enumerate(jobs) if job.key == protected and job.arm == "factual"]
    if len(blocked) != 1 or protected not in wanted or len(set(identities)) != len(jobs):
        raise ValueError("Invalid protected ordinal")
    index = db.execute("SELECT n,identity,sent,digest FROM attempts ORDER BY n").fetchall()
    if len(index) != len(jobs):
        raise ValueError("Missing held reservations")
    for i, (n, identity, sent, digest) in enumerate(index):
        if n != i or identity != identities[i] or sent != bool(jobs[i].body) or not digest:
            raise ValueError("Held reservation drift")
    for n, job in enumerate(jobs):
        if job.arm != "factual" or job.key not in wanted or job.key == protected:
            continue
        record = db.execute(
            "SELECT result FROM attempts WHERE n=? AND identity=? AND n<>?",
            (n, identities[n], blocked[0]),
        ).fetchone()
        if not record or panel.digest(record[0]) != index[n][3]:
            raise ValueError("Unverified held response")
        row = ledger.validate_outputs([job], [json.loads(record[0])])[job.arm, job.key]
        yield job.key, row


def held_data(rule):
    plan = dev.protocol()["held"]
    clips = {r["key"]: r for r in prior.subset("test") if r["primary"]}
    protected = protection()
    if len(clips) != plan["primary"] or protected not in clips:
        raise ValueError("Incorrect primary cohort")
    codes = panel.read(prior.GRADES)["codes"]
    old = panel.read(ledger.DECISIONS)["accept"]["first"]
    refusal = panel.read(panel.DESIGN)["inputs"]["abstention"]
    jobs = ledger.jobs("test")
    path = ledger.checkpoint_path("test").resolve().as_uri() + "?mode=ro&immutable=1"
    clip = clips[protected]
    rows = {
        protected: selective.Example((clip["region"], clip["reader"]), "I", "protected", None, None)
    }
    with closing(sqlite3.connect(path, uri=True)) as db:
        for key, row in _unprotected_predictions(db, jobs, clips, protected):
            if key in rows:
                raise ValueError("Duplicate held recording")
            item = metrics.proposal(row, refusal)
            clip = clips[key]
            code = "F" if item.status == "failure" else codes[
                prior.blind_id(clip["question"], item.answer)
            ]
            rows[key] = dev.decision_input(clip, item, code)
    if rows.keys() != clips.keys() or any(
        selective.decide(row, "old", rule) != old[key] for key, row in rows.items()
    ):
        raise ValueError("Old gate disagreement")
    return [rows[key] for key in clips]


def ratio(count, total):
    return count / total if total else None


def is_proposal(row):
    return row.status in {"answer", "protected"}


def aggregate(rows, choices, unknown):
    accepted = [unknown if x is None else x for x in choices]
    counts = Counter(
        r.code if ok or not is_proposal(r) else "G"
        for r, ok in zip(rows, accepted, strict=True)
    )
    eligible = sum(is_proposal(r) for r in rows)
    emitted = sum(accepted)
    correct = sum(r.code == "C" for r in rows)
    uniform = {
        code: ratio(emitted * sum(r.code == code and is_proposal(r) for r in rows), eligible)
        for code in ("C", "W")
    }
    return {
        "n": len(rows), "eligible": eligible, "emitted": emitted,
        "counts": dict(counts), "retention": ratio(counts["C"], correct),
        "wrong_all": ratio(counts["W"], len(rows)),
        "wrong_per_proposal_emitted": ratio(counts["W"], emitted),
        "coverage": ratio(emitted, len(rows)), "matched_uniform_expected": uniform,
    }


def paired(rows, decisions):
    effects = {}
    for name in COMPARISONS:
        transitions = Counter()
        for row, fused, other in zip(rows, decisions["fusion"], decisions[name], strict=True):
            if row.code in {"C", "W"} and fused != other:
                transitions[row.code + ("_gained" if fused else "_lost")] += 1
        effects[name] = {
            key: transitions[key] for key in ("C_gained", "C_lost", "W_gained", "W_lost")
        }
    return effects


def summarize(rows, rule):
    decisions = {name: [selective.decide(r, name, rule) for r in rows] for name in POLICIES}
    arms = {}
    for name, choices in decisions.items():
        arms[name] = aggregate(rows, choices, False)
        if None in choices:
            arms[name]["if_protected_emitted"] = aggregate(rows, choices, True)
    return {"arms": arms, "fusion_minus": paired(rows, decisions)}


def signed_changes(rows, rule):
    totals = Counter()
    for row in rows:
        if row.code not in ("C", "W"):
            continue
        totals[row.code] += 1
        fused = selective.decide(row, "fusion", rule)
        totals["fusion_" + row.code] += fused
        for name in COMPARISONS:
            totals[name + "_" + row.code] += fused - selective.decide(row, name, rule)
    return totals


def effect_rates(counts, n):
    return {
        "fusion_retention": ratio(counts["fusion_C"], counts["C"]),
        "fusion_wrong_all": ratio(counts["fusion_W"], n),
        **{
            "fusion_minus_" + name + "_" + code + "_all": ratio(counts[name + "_" + code], n)
            for name in COMPARISONS for code in ("C", "W")
        },
    }


def interval(sample):
    valid = sorted(x for x in sample if x is not None)
    return {
        "valid": len(valid),
        "interval": [valid[ceil(q * len(valid)) - 1] for q in (.025, .975)] if valid else None,
    }


def sensitivity(rows, rule, config):
    readers = defaultdict(list)
    for row in rows:
        readers[row.reader].append(row)
    blocks = defaultdict(list)
    jackknife = {}
    for reader, items in sorted(readers.items()):
        blocks[reader[0]].append((len(items), signed_changes(items, rule)))
        remaining = [r for r in rows if r.reader != reader]
        jackknife[f"{reader[0]}_{reader[1]}"] = effect_rates(
            signed_changes(remaining, rule), len(remaining)
        )
    random = Random(config["seed"])
    samples = defaultdict(list)
    for _ in range(config["draws"]):
        counts = Counter()
        n = 0
        for block in blocks.values():
            for _ in block:
                size, changes = random.choice(block)
                n += size
                counts.update(changes)
        for key, value in effect_rates(counts, n).items():
            samples[key].append(value)
    return {
        "readers": len(readers),
        "by_region": {
            region: summarize([r for r in rows if r.reader[0] == region], rule)
            for region in blocks
        },
        "without_reader": jackknife,
        "bootstrap": {k: interval(v) for k, v in samples.items()},
    }


def evaluate():
    plan = dev.protocol()
    saved = panel.read(dev.CALIBRATION)
    if saved != dev.calibrate():
        raise ValueError("Dev calibration drift")
    rule = saved["rule"]
    rows = held_data(rule)
    result = summarize(rows, rule)
    known = panel.read(prior.MANUAL)["counts"]
    arms = result["arms"]
    if arms["baseline"]["counts"] != known["factual"] or arms["old"]["counts"] != known["gate"]:
        raise ValueError("Failed to reproduce sealed grade counts")
    result.update({
        "calibration": panel.fingerprint(dev.CALIBRATION),
        "evaluation": panel.fingerprint(Path(__file__)),
        "status": plan["status"],
        "criteria_met": (
            arms["fusion"]["retention"] * 100 >= rule["retention_percent"]
            and arms["fusion"]["counts"].get("W", 0) < arms["first"]["counts"].get("W", 0)
        ),
        "uncertain_decisions": sum(r.status == "protected" for r in rows),
        "sensitivity": sensitivity(rows, rule, plan["held"]["bootstrap"]),
    })
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["score", "verify"])
    args = parser.parse_args()
    result = evaluate()
    if args.action == "score":
        panel.freeze(RESULT, result)
    if panel.read(RESULT) != result:
        raise ValueError("Held diagnostic drift")
    print("criteria met", result["criteria_met"], panel.fingerprint(RESULT))
    print(panel.packed(result["arms"]))
    print(panel.packed(result["fusion_minus"]))
