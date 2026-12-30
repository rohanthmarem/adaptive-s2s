import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from scripts import reasoning_readback_inventory as inventory
from scripts import reasoning_readback_lock as lock
from scripts import reasoning_readback_prepare as refusal
from scripts import reasoning_readback_schema as schema

SUPPORT = "33a44011de19d2b5ecc6d6f3d44e51370b87d0e316e00dbc4168e73bcc95a20b"


def registration():
    plan = lock.decode(lock.committed(lock.receipt("support_plan"), SUPPORT))
    original, _, _ = lock.chain("census")
    population = original["population"]
    for split in ("train", "held"):
        expected = population[split]
        counts = [expected[key] for key in ("speakers", "list_groups", "pairs_per_speaker", "pairs")]
        lock.require(plan["budget"][split] == counts, "budget_changed")
    fraction = population["max_unusable_pair_fraction_each"]
    lock.require(plan["budget"]["per_speaker_minimum_provisional_pairs"] ==
                 population["target_pairs_per_speaker"] * (1 - fraction)
                 and plan["budget"]["max_lost_original_pairs_fraction"] ==
                 population["max_unusable_pair_fraction"], "limits_changed")
    lock.require(plan["parent_plan"] == lock.PLAN_SHA and plan["census"] == schema.CENSUS
                 and plan["schema"] == refusal.SCHEMA and plan["archive_sha256"] == schema.PINS
                 and plan["refusal_sources"] == lock.sources("prepare"), "registration")
    return plan, original


def require_refusal(record, identity, expected):
    initial = {**identity, "start": record["start"], "pass": False}
    lock.require(all(record[key] == value for key, value in initial.items()) and record["pass"] is False
                 and record["attempt"] == hashlib.sha256(lock.encoded(initial)).hexdigest()
                 and expected["stop"] and record.get("metrics") == expected
                 and expected["pass"] is False and expected["audio_accessed"] is False
                 and expected["selection"] is False and expected["predictions"] == 0,
                 "invalid_refusal")


def binding():
    plan, original = registration()
    previous, identity, history = lock.chain("prepare")
    lock.require(previous == original, "registration_drift")
    raw = lock.committed(lock.receipt("prepare"))
    require_refusal(lock.decode(raw), identity, refusal.evaluate(original, history))
    return (plan, original, history["census"]["archives"],
            {"study": "P100B", "stage": "support", "plan": SUPPORT,
             "sources": lock.sources("support"), "previous": hashlib.sha256(raw).hexdigest()})


def assignment(groups, population):
    sizes = Counter(groups.values())
    documented = {s for pair in population["forced_train_lists"] for s in pair}
    forced = documented | {s for s, group in groups.items() if sizes[group] > 1}
    order = sorted(groups.keys() - forced, key=lambda s: (lock.rank("held", s), s))
    held = set(order[:population["held"]["speakers"]])
    return {s: "held" if s in held else "train" for s in groups}, len(forced)


def capacity(eligible, groups, original, minimum):
    population = original["population"]
    nominal = population["target_pairs_per_speaker"]
    roles, forced = assignment(groups, population)
    used = set()
    reports = {}
    failures = []
    total_retained = 0
    for split in ("train", "held"):
        reference = population[split]
        quota = reference["pairs_per_speaker"]
        speakers = sorted(s for s in roles if roles[s] == split)
        retained = []
        short = 0
        exhausted = 0
        for s in speakers:
            options = eligible[s] - used
            if len(eligible[s]) < minimum:
                short += 1
                continue
            if len(options) < quota:
                exhausted += 1
                continue
            selection = sorted(options, key=lambda code: (lock.rank("pair", s, code), code))[:quota]
            used.update(selection)
            retained.append(s)
        retained_groups = {groups[s] for s in retained}
        baseline = sum(len(eligible[s]) for s in speakers)
        kept = sum(len(eligible[s]) for s in retained)
        total_retained += kept
        supported = {"speakers": len(retained), "list_groups": len(retained_groups),
                     "pairs": len(retained) * quota, "takes": len(retained) * quota * 2,
                     "main": len(retained) * quota * 4, "override": len(retained) * quota * 2}
        deficits = {key: max(0, reference[key] - n) for key, n in supported.items()}
        failures.extend(f"{split}_{key}_shortfall" for key in ("speakers", "list_groups", "pairs")
                        if deficits[key])
        reports[split] = {"original": reference, "provisional_capacity": supported,
                          "shortfalls": deficits, "assigned_before_exclusion": len(speakers),
                          "below_35": short, "quota_exhausted": exhausted,
                          "eligible_before_whole_speaker": baseline, "eligible_retained": kept,
                          "pairs_removed_with_speakers": baseline - kept,
                          "support_histogram": dict(Counter(str(len(eligible[s])) for s in speakers))}
    denominator = nominal * population["speakers"]
    loss = denominator - total_retained
    lock.require(0 <= loss <= denominator and len(used) == sum(
        r["provisional_capacity"]["pairs"] for r in reports.values()), "capacity_accounting")
    if loss > denominator * population["max_unusable_pair_fraction"]:
        failures.append("aggregate_loss")
    return {"splits": reports, "nominal_pairs": denominator, "nominal_takes": 2 * denominator,
            "nominal_speakers": population["speakers"], "force_train_count": forced,
            "observed_list_groups": len(set(groups.values())),
            "group_size_histogram": dict(Counter(str(n) for n in Counter(groups.values()).values())),
            "after_exclusions": total_retained, "lost_vs_nominal": loss, "fraction_lost": loss / denominator,
            "original_quota_feasible": not failures, "structural_failures": failures}


def evaluate(plan, original, stamps):
    lo, hi = plan["identity"]["roster"]
    speakers = set(range(lo, hi + 1))
    with lock.archive(original, "json", stamps["json"]) as (_, archive, table):
        rows, aliases, flags = inventory.records(archive, table, speakers)
    with lock.archive(original, "alignment", stamps["alignment"]) as (_, archive, table):
        clocks = inventory.alignment(archive, table, speakers, original["audio"])
    eligible, groups, targets, report = inventory.screen(
        rows, clocks, aliases, speakers, plan["lists"]["edge_minimum_shared_targets"]
    )
    known = lock.decode(lock.committed(lock.receipt("schema"), refusal.SCHEMA))["metrics"]
    lock.require(all(report[k] == known["join"][k] for k in ("matched", "metadata_only", "alignment_only"))
                 and report["metadata_rows"] == known["metadata"]["events"]["rows"]
                 and report["malformed_targets"] == known["metadata"]["events"]["malformed_target"]
                 and report["excess_duplicate_rows"] == known["metadata"]["duplicate_keys"]
                 and report["pairwise_target_intersections"] == known["metadata"]["pairwise_list_intersection"],
                 "inventory_reconciliation")
    report["documented_intersections"] = [
        len(targets[a] & targets[b]) for a, b in original["population"]["forced_train_lists"]
    ]
    lock.require(report["documented_intersections"] == known["metadata"]["known_list_intersections"],
                 "documented_groups")
    support = capacity(eligible, groups, original, plan["budget"]["per_speaker_minimum_provisional_pairs"])
    report["missing_vs_nominal_takes"] = support["nominal_takes"] - report["metadata_rows"]
    report["unavailable_pairs_before_whole_speakers"] = (
        support["nominal_pairs"] - report["provisional_pairs_after_clock"]
    )
    report["additional_pairs_lost_to_whole_speakers"] = (
        report["provisional_pairs_after_clock"] - support["after_exclusions"]
    )
    return {"pass": False, "audit_complete": True, "flags": flags, "inventory": report, "budget": support,
            "status_semantics": plan["evidence"]["status"], "certified_word_pairs": 0,
            "audio_accessed": False, "inference": False, "qualifies_signal": False,
            "stop": support["structural_failures"] + ["unconfirmed_marker_semantics", "no_word_confirmation"]}


def run(until=None):
    lock.single_thread()
    target = lock.receipt("support")
    attempt = lock.ROOT / "support.started.json"
    lock.require(not target.exists() and not attempt.exists(), "stage_already_attempted")
    plan, original, stamps, header = binding()
    started = time.monotonic()
    result = {**header, "pass": False, "start": lock.now()}
    result["attempt"] = lock.seal(attempt, result)
    try:
        with lock.limits("census", until):
            lock.require(Path(__file__).resolve() == Path.cwd() / "scripts/reasoning_readback_support.py",
                         "stage_source")
            summary = evaluate(plan, original, stamps)
            lock.require(binding() == (plan, original, stamps, header), "source_drift")
        result["metrics"] = summary
    except Exception as exc:
        result["stop"] = str(exc) if isinstance(exc, lock.Stop) else type(exc).__name__
    result.update(end=lock.now(), elapsed_s=time.monotonic() - started, peak_rss_bytes=lock.peak())
    lock.seal(target, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", type=int)
    result = run(parser.parse_args().until)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    raise SystemExit(1 if "metrics" in result else 2)
