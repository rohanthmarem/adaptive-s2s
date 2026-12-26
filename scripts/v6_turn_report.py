import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from scripts.mapaction_data import LOCK
from scripts.maptask_download import checksum, read_checked
from scripts.maptask_eval import auc, load_records
from scripts.maptask_open_report import paired, pairs
from scripts.maptask_report import common_surfaces
from scripts.v6_cache import cached
from scripts.v6_qwen_scope import PLAN, gate_scores, inventory, measure
from scripts.v6_turn_semantics import BASE, SPEC, stamp


def mapped(names, values):
    return dict(zip(names, values, strict=True))


def decisions(names, matrix):
    if (matrix.shape != (len(names), 4) or len(set(names)) != len(names)
            or not np.isfinite(matrix).all() or not np.isin(matrix[:, 3], [-1, 0, 1]).all()):
        raise ValueError("Invalid calibrated dialogue predictions")
    scope, choice, reply, actions = matrix.T
    return tuple(mapped(names, x.tolist()) for x in (expit(scope), choice, reply, actions.astype(int)))


def filtered(scope, actions, cut):
    if scope.keys() != actions.keys():
        raise ValueError("Mismatched gate inputs")
    return {k: v if scope[k] > cut else -1 for k, v in actions.items()}


def assess(metric):
    criteria = SPEC["criterion"]
    return all(
        metric["request_" + k] is not None and metric["request_" + k] >= criteria[k]
        for k in ("precision", "recall")
    ) and all(
        metric[k] is not None and metric[k] <= criteria[k]
        for k in ("other_to_ack", "other_to_request", "instruction_to_request")
    )


def readout():
    file = BASE / "decisions.npz"
    pins = stamp()
    if not cached(file, pins):
        raise ValueError("Frozen predictions missing or stale")
    with np.load(file, allow_pickle=False) as src:
        card = json.loads(src["card"].tobytes())
        names = card.pop("ids")
        records = {k: decisions(names, src[k]) for k in (*SPEC["models"], "permute_speech_exact", "permute_prior")}
        weights = {k: src["pool_" + k].tolist() for k in SPEC["models"]}
    scope_plan = json.loads(PLAN.read_bytes())
    if (scope_plan["gates"] != SPEC["acoustic_lock"] or SPEC["use_test"]
            or SPEC["stage"] != "development" or scope_plan["split"] != "dev"):
        raise ValueError("Expected locked development sources")
    truth = load_records("dev")
    by_id = {r["id"]: r for r in truth}
    if names != list(by_id):
        raise ValueError("Development rows changed")
    baseline = json.loads(read_checked(LOCK, SPEC["acoustic_lock"]))
    previous, fixed, old_choice = gate_scores("full", names, baseline)
    records["original"] = previous, old_choice, None, fixed
    qwen = inventory(truth, scope_plan)
    primary = SPEC["primary"]
    for key, scope, source in [
        ("query_filter_qwen", records[primary][0], "audio"),
        ("existing_filter_qwen", previous, "audio"),
        ("new_filter_permuted", records[primary][0], "permuted_same_text_role"),
    ]:
        margin, output = qwen[source]
        records[key] = scope, margin, None, filtered(scope, output, scope_plan["scope_cut"])

    matched = pairs(truth, common_surfaces("target"))
    replies = [r for r in truth if r["next_reply"] is not None]
    eligible = [r for r in truth if r["target"] is not None]
    domain = [{"id": r["id"], "inside": int(r["target"] is not None)} for r in truth]
    results = {}
    reference = records[SPEC["reference_action"]][3]
    for name, (scope, choice, reply, actions) in records.items():
        result = measure(truth, by_id, matched, choice, actions, reference)
        result["criterion"] = assess(result["all"])
        result["auc"] = {
            "scope": auc(domain, scope, "inside"),
            "conditional": auc(eligible, choice, "target"),
            "next_reply": auc(replies, reply, "next_reply") if reply is not None else None,
        }
        results[name] = result
    contrasts = {}
    for candidate, reference in [(primary, k) for k in ("original", "text", "raw", "speech_current",
                                                          "permute_speech_exact", "permute_prior")] + [
        ("query_filter_qwen", "existing_filter_qwen"), ("query_filter_qwen", "new_filter_permuted")
    ]:
        _, choice, _, actions = records[candidate]
        contrasts[f"{candidate}_vs_{reference}"] = paired(
            by_id, matched["primary"], choice, actions, records[reference][3]
        )
    return {
        "phase": SPEC["stage"], "selection": SPEC["selection"], "dev_seen": SPEC["dev_seen"],
        "sources": {**pins, "predictions": checksum(file), "scorer": checksum(Path(__file__)),
                    "qwen_protocol": checksum(PLAN), "qwen_seal": scope_plan["qwen"]},
        "training": {**card, "weights": weights},
        "rows": len(names), "instructions": sum(r["act"] == "instruct" for r in truth),
        "arms": results, "pairs": contrasts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = readout()
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, stats in result["arms"].items():
        table = stats["all"]
        print(name, stats["pairs"]["primary"]["both_right"], table["instruction_errors"],
              *[round(table[k], 4) for k in ("request_precision", "request_recall")], stats["criterion"])
