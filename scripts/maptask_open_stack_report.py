import argparse
import json
import math

from scripts.maptask_download import ROOT, checksum, read_checked, save
from scripts.maptask_eval import load_records
from scripts.maptask_open_diagnostics import LOCK_SHA
from scripts.maptask_open_report import (
    BINARY_LOCK,
    OPEN,
    frozen,
    paired,
    pairs,
    report_scores,
)
from scripts.maptask_report import DIR, common_surfaces, encode, rounded

PIN = "911e76ff6f7e00d8f5b65cff07b817adf13deb449de9d41f16b598c152362ac5"
SPEC = json.loads(read_checked(DIR / "maptask_open_stack_protocol.json", PIN))
FOLDER = OPEN / "stack"
LOCK = DIR / "maptask_open_stack_lock.json"


def freeze():
    paths = ("open_stack", "open_stack_report", "open_report", "open_diagnostics", "eval")
    return {
        "protocol": PIN,
        "base": LOCK_SHA,
        "frozen": BINARY_LOCK,
        "code": {k: checksum(ROOT / "scripts" / f"maptask_{k}.py") for k in paths},
        "scores": {k: checksum(FOLDER / (k + ".json")) for k in SPEC["inputs"]},
    }


def validate(payload, ids, source):
    if (payload["protocol"], payload["base_lock"], payload["input"]) != (PIN, LOCK_SHA, source) or payload[
        "ids"
    ] != ids:
        raise ValueError("Incorrect policy provenance")
    for p in payload["posterior"]:
        if not all(0 <= v <= 1 for v in p) or len(p) != 3 or not math.isclose(sum(p), 1):
            raise ValueError("Invalid action probabilities")
    if len(payload["posterior"]) != len(ids):
        raise ValueError("Incomplete posterior")
    for family in ("plain", "exploratory"):
        for budget in SPEC["selection"]["request_budgets"]:
            key = family + "/" + str(budget)
            rule = payload["rules"][key]
            values = payload["actions"][key]
            if len(values) != len(ids) or not set(values) <= {-1, 0, 1}:
                raise ValueError("Missing actions")
            if family == "plain" and rule["membership"] != 0:
                raise ValueError("Membership in primary policy")


def summarize(metrics):
    main = metrics["matched"]["primary"]
    data = metrics["all"]
    return [
        main["both_right"],
        main["both_covered"],
        main["rank"],
        data["request_recall"],
        data["ack_recall"],
        data["request_precision"],
        data["other_to_request"],
        data["nonrequest_to_request"],
        data["instruction_to_request"],
        data["other_to_ack"],
        data["coverage"],
        data["risk"],
        data["request_auc"],
        data["request_brier"],
    ]


def compare(lock):
    if read_checked(LOCK, lock) != encode(freeze()):
        raise ValueError("Changed policy lock")
    settings = SPEC["primary"]
    source = settings["input"]
    binary = json.loads(read_checked(DIR / "maptask_lock.json", BINARY_LOCK))
    omit = common_surfaces("target")
    rows = load_records("dev")
    groups = pairs(rows, omit)
    ids = [r["id"] for r in rows]
    by_id = dict(zip(ids, rows, strict=True))
    base, reference = frozen(rows, source, binary["dev"]["scores"]["target"][source])
    baseline = report_scores(rows, groups, base, reference)
    results = {"frozen_binary": baseline}
    contrasts = {}
    candidate = f"{source}/plain/{settings['budget']}"
    for arm in SPEC["inputs"]:
        payload = json.loads((FOLDER / (arm + ".json")).read_bytes())
        validate(payload, ids, arm)
        proba = dict(zip(ids, (p[1] for p in payload["posterior"]), strict=True))
        for k, decisions in payload["actions"].items():
            key = arm + "/" + k
            actions = dict(zip(ids, decisions, strict=True))
            metrics = report_scores(rows, groups, proba, actions, reference)
            metrics["rule"] = payload["rules"][k]
            results[key] = metrics
            if k.startswith("exploratory/"):
                control = payload["actions"][k.replace("exploratory/", "plain/")]
                contrasts[key] = paired(
                    by_id, groups["primary"], proba, actions, dict(zip(ids, control, strict=True))
                )
    primary = results[candidate]
    main = primary["all"]
    gain = primary["matched"]["primary"]["speaker_delta"]["delta"]
    decision = {
        "false_request_rates": max(
            main[k] for k in ("instruction_to_request", "other_to_request", "nonrequest_to_request")
        )
        < 0.1,
        "recall": main["request_recall"] >= 0.45,
        "strict_pair_gain": gain >= 0.05,
    }
    passed = all(decision.values())
    path = FOLDER / "metrics.json"
    save(path, encode({"results": results, "comparisons": contrasts}))
    columns = [
        "both_right",
        "both_covered",
        "rank_p_request",
        "request_recall",
        "ack_recall",
        "request_precision",
        "other_to_request",
        "nonrequest_to_request",
        "instruction_to_request",
        "other_to_ack",
        "coverage",
        "risk",
        "request_auc",
        "request_brier",
    ]
    return rounded(
        {
            "lock": lock,
            "part": "dev",
            "primary": candidate,
            "criteria": decision,
            "passes": passed,
            "columns": columns,
            "metrics": {k: summarize(v) for k, v in results.items()},
            "primary_details": primary,
            "exploratory_details": results[candidate.replace("/plain/", "/exploratory/")],
            "exploratory_vs_plain": {k: v["speaker_delta"] for k, v in contrasts.items()},
            "full_sha": checksum(path),
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_mutually_exclusive_group(required=True)
    sub.add_argument("--freeze", action="store_true")
    sub.add_argument("--lock-sha")
    opt = p.parse_args()
    if opt.freeze:
        save(LOCK, encode(freeze()))
        print(checksum(LOCK))
    else:
        data = compare(opt.lock_sha)
        dest = DIR / "maptask_open_stack_dev.json"
        save(dest, encode(data))
        print(checksum(dest))
        print(data["criteria"])
        for k, v in data["metrics"].items():
            if k.endswith("/0.06") or k == "frozen_binary":
                print(k, v)
