from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from statistics import fmean

from scripts.maptask_download import ROOT, WORK, checksum, read_checked, save
from scripts.maptask_eval import auc, clustered, load_records, match, rank
from scripts.maptask_report import DIR, PROBES, common_surfaces, encode, rounded

OPEN = WORK / "open"
BINARY_LOCK = "7dfcc6771340210f6c590271c4c2d681d991d1a05c5d3e77219b11ffc7e4c65e"
REQUEST = 1
ACK = 0
ABSTAIN = -1


def decide(request, ack, cuts):
    a, b = cuts
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (request, ack, a, b)):
        raise ValueError("Invalid action probabilities")
    fire = request > a
    accept = ack > b
    if fire and accept:
        left = request * b
        right = ack * a
        return REQUEST if left > right else ACK if left < right else ABSTAIN
    return REQUEST if fire else ACK if accept else ABSTAIN


def ratio(a, b):
    return a / b if b else None


def counts(rows, actions):
    tally = Counter((r["target"], actions[r["id"]]) for r in rows)
    fired = sum(v for (_, action), v in tally.items() if action == REQUEST)
    accepted = sum(v for (_, action), v in tally.items() if action == ACK)
    req = sum(r["target"] == REQUEST for r in rows)
    ack = sum(r["target"] == ACK for r in rows)
    other = len(rows) - req - ack
    instructions = [r for r in rows if r["act"] == "instruct"]
    positives = tally[REQUEST, REQUEST]
    correct = positives + tally[ACK, ACK]
    return {
        "n": len(rows),
        "request_calls": fired,
        "ack_calls": accepted,
        "abstentions": len(rows) - fired - accepted,
        "coverage": ratio(fired + accepted, len(rows)),
        "risk": ratio(fired + accepted - correct, fired + accepted),
        "request_precision": ratio(positives, fired),
        "request_recall": ratio(positives, req),
        "ack_recall": ratio(tally[ACK, ACK], ack),
        "other_to_request": ratio(tally[None, REQUEST], other),
        "other_to_ack": ratio(tally[None, ACK], other),
        "other_rejection": ratio(tally[None, ABSTAIN], other),
        "instruction_to_request": ratio(
            sum(actions[r["id"]] == REQUEST for r in instructions), len(instructions)
        ),
        "ack_to_request": ratio(tally[ACK, REQUEST], ack),
        "nonrequest_to_request": ratio(fired - positives, len(rows) - req),
        "in_scope_coverage": ratio(req + ack - tally[REQUEST, ABSTAIN] - tally[ACK, ABSTAIN], req + ack),
        "macro_recall": fmean([positives / req, tally[ACK, ACK] / ack, tally[None, ABSTAIN] / other])
        if min(req, ack, other) > 0
        else None,
    }


def pairs(rows, omit):
    keep = [r for r in rows if r["text"] not in omit]
    return {
        "primary": match(rows),
        "duration": match(rows, ratio=1.25),
        "no_overlap": match([r for r in rows if not r["overlap_frames"]]),
        "dialogue": match(rows, fields=("text", "speaker", "role", "dialogue")),
        "omit_top_2": match(keep),
    }


def paired(rows, examples, scores, actions, reference=None):
    def success(values):
        return [int(values[a] == REQUEST and values[b] == ACK) for a, b in examples]

    right = success(actions)
    covered = sum(actions[a] != ABSTAIN and actions[b] != ABSTAIN for a, b in examples)
    out = {
        "n": len(examples),
        "both_right": sum(right),
        "both_covered": covered,
        "either_abstained": len(examples) - covered,
        "both_wrong": sum(actions[a] == ACK and actions[b] == REQUEST for a, b in examples),
        "strict_rate": ratio(sum(right), len(examples)),
        "rank": fmean(rank(scores[a], scores[b]) for a, b in examples) if examples else None,
    }
    if reference is not None:
        delta = [a - b for a, b in zip(right, success(reference), strict=True)]
        for field in ("speaker", "group"):
            out[field + "_delta"] = clustered(delta, [rows[a][field] for a, _ in examples])
    return out


def report_scores(rows, subsets, scores, actions, reference=None):
    by_id = {r["id"]: r for r in rows}
    mapped = [{"id": r["id"], "event": int(r["target"] == REQUEST)} for r in rows]
    base = counts(rows, actions)
    base["request_auc"] = auc(mapped, scores, "event")
    base["request_brier"] = fmean((scores[r["id"]] - r["event"]) ** 2 for r in mapped)
    return {
        "all": base,
        "matched": {k: paired(by_id, p, scores, actions, reference) for k, p in subsets.items()},
        "by_act": {
            act: dict(Counter(str(actions[r["id"]]) for r in rows if r["act"] == act))
            for act in sorted({r["act"] for r in rows})
        },
        "by_group": {
            k: counts([r for r in rows if r["group"] == k], actions)
            for k in sorted({r["group"] for r in rows})
        },
    }


def frozen(rows, source, digest):
    path = PROBES / "dev" / "target" / (source + ".json")
    raw = json.loads(read_checked(path, digest))
    margins = raw["scores"]
    if raw["model"] != source or raw["part"] != "dev" or list(margins) != [r["id"] for r in rows]:
        raise ValueError("Incorrect frozen binary predictions")
    scores = {
        k: (1 / (1 + math.exp(-v)) if v >= 0 else math.exp(v) / (1 + math.exp(v))) for k, v in margins.items()
    }
    return scores, {k: int(v > 0) for k, v in margins.items()}


def policy_scores(rows, name, lock):
    data = json.loads(read_checked(OPEN / "scores" / (name + ".json"), lock["sha256"]))
    if data["name"] != name or data["ids"] != [r["id"] for r in rows]:
        raise ValueError("Policy data misaligned")
    return dict(zip(data["ids"], data["request"], strict=True)), dict(
        zip(data["ids"], data["ack"], strict=True)
    )


def decision(policy, base, rules):
    full = policy["all"]
    gain = policy["matched"]["primary"]["strict_rate"] - base["matched"]["primary"]["strict_rate"]
    tests = {
        "other": full["other_to_request"] <= rules["off_target_max"],
        "all_nonrequests": full["nonrequest_to_request"] <= rules["nonrequest_false_positive_max"],
        "instructions": full["instruction_to_request"] <= rules["instruction_false_positive_max"],
        "request_recall": full["request_recall"] >= rules["minimum_request_recall"],
        "strict_both": gain >= rules["minimum_absolute_both_correct_gain"],
    }
    return {**tests, "passes": all(tests.values()), "absolute_gain": gain}


def evaluate(lock_sha):
    lock = json.loads(read_checked(DIR / "maptask_open_lock.json", lock_sha))
    protocol = json.loads(read_checked(DIR / "maptask_open_protocol.json", lock["protocol"]))
    binary = json.loads(read_checked(DIR / "maptask_lock.json", BINARY_LOCK))
    if any(checksum(ROOT / "scripts" / ("maptask_" + k + ".py")) != v for k, v in lock["code"].items()):
        raise ValueError("Code changed since open-set calibration")
    corpus = json.loads(read_checked(DIR / "maptask_corpus.json", protocol["corpus_sha256"]))
    if checksum(WORK / "dev" / "integrity.json") != corpus["parts"]["dev"]["integrity"]:
        raise ValueError("Development corpus changed")
    roots = protocol["main"]
    focus = roots["input"] + "/" + roots["policy"]
    budget = str(roots["budget"])
    omit = common_surfaces("target")
    rows = load_records("dev")
    subsets = pairs(rows, omit)
    pools = {}
    for source in protocol["inputs"]:
        pools[source + "/frozen_binary"] = frozen(rows, source, binary["dev"]["scores"]["target"][source])
    comparator = roots["input"] + "/frozen_binary"
    reference = pools[comparator][1]
    reports = {k: report_scores(rows, subsets, s, a, reference) for k, (s, a) in pools.items()}
    curves = {}
    curves_keys = [
        "request_recall",
        "request_precision",
        "nonrequest_to_request",
        "other_to_request",
        "instruction_to_request",
        "other_rejection",
        "coverage",
        "risk",
    ]
    by_id = {r["id"]: r for r in rows}
    for name, cfg in sorted(lock["policies"].items()):
        request, ack = policy_scores(rows, name, cfg)
        curves[name] = {}
        for x, cuts in cfg["cuts"].items():
            actions = {k: decide(p, ack[k], cuts) for k, p in request.items()}
            metrics = counts(rows, actions)
            grouped = paired(by_id, subsets["primary"], request, actions)
            curves[name][x] = [metrics[k] for k in curves_keys] + [
                grouped["both_right"],
                grouped["both_covered"],
            ]
            if x == budget:
                reports[name] = report_scores(rows, subsets, request, actions, reference)
                pools[name] = request, actions
    candidate = reports[focus]
    main = decision(candidate, reports[comparator], protocol["decision"])
    original = json.loads(read_checked(DIR / "maptask_dev.json", protocol["frozen_binary_development"]))
    gold = original["results"]["target"]["matched"]["primary"]["models"][roots["input"]]
    if reports[comparator]["matched"]["primary"]["both_right"] != gold[1]:
        raise ValueError("Binary reference changed")
    comparisons = {
        name: paired(by_id, subsets["primary"], *pools[focus], pools[name][1])
        for name in pools
        if name != focus
    }
    payload = {
        "main": focus,
        "budget": float(budget),
        "results": reports,
        "comparisons": comparisons,
        "curves": curves,
        "curve_columns": curves_keys + ["both_right", "both_covered"],
        "decision": main,
    }
    path = OPEN / "dev_metrics.json"
    save(path, encode(payload))
    overall = [
        "request_precision",
        "request_recall",
        "ack_recall",
        "other_to_request",
        "other_to_ack",
        "other_rejection",
        "instruction_to_request",
        "ack_to_request",
        "nonrequest_to_request",
        "in_scope_coverage",
        "coverage",
        "risk",
        "macro_recall",
        "request_auc",
        "request_brier",
    ]
    strict = ["rank", "both_right", "both_wrong", "both_covered"]
    aggregate = {
        k: {
            "all": [v["all"][f] for f in overall],
            "matched": [v["matched"]["primary"][f] for f in strict],
            "strict_gain": v["matched"]["primary"]["speaker_delta"]["delta"],
        }
        for k, v in reports.items()
    }
    return rounded(
        {
            "lock": lock_sha,
            "split": "dev",
            "frozen_binary_lock": BINARY_LOCK,
            "main": focus,
            "budget": float(budget),
            "decision": main,
            "actions": {"1": "request", "0": "acknowledge", "-1": "abstain"},
            "all_columns": overall,
            "matched_columns": strict,
            "policy_metrics": aggregate,
            "main_metrics": candidate,
            "main_both_correct_vs": {k: v["speaker_delta"] for k, v in comparisons.items()},
            "full_sha256": checksum(path),
            "curve_columns": payload["curve_columns"],
            "curves": curves,
        }
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock-sha", required=True)
    opt = parser.parse_args()
    result = evaluate(opt.lock_sha)
    path = DIR / "maptask_open_dev.json"
    save(path, encode(result))
    print(path.name, checksum(path))
    print(json.dumps(result["decision"], sort_keys=True))
    print(result["main_metrics"]["all"])
    print(result["main_metrics"]["matched"]["primary"])


if __name__ == "__main__":
    main()
