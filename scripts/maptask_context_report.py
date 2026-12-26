from __future__ import annotations

import argparse
import json
import math

from scripts.maptask_context import CORPUS, OUTPUT, PIN, SPEC
from scripts.maptask_context_cache import CACHE, INDEX
from scripts.maptask_download import ROOT, WORK, checksum, read_checked, save
from scripts.maptask_eval import (
    TASKS,
    auc,
    binary_summary,
    load_records,
    match,
    pair_summary,
)
from scripts.maptask_open_report import counts, paired, pairs
from scripts.maptask_report import DIR, common_surfaces, encode, rounded

LOCK = DIR / "maptask_context_lock.json"
CONFIG = SPEC["primary"]
FIT_DIR = OUTPUT / "scores"
DATASET = "4443193be3f3ca72dc75f16eab8152f98e55aea6d3ba1aedd9cc0293d6ea6eb7"


def variants(view):
    return ("dev",) if view == "none" else ("dev", "exact", "broad")


def check(arm, payload, ids):
    source, view = arm.split("/")
    if (payload["source"], payload["view"], payload["protocol"], payload["features"], payload["base"]) != (
        source,
        view,
        PIN,
        DATASET,
        SPEC["frozen_open_scores"],
    ):
        raise ValueError("Incorrect arm provenance")
    if ids != payload["ids"] or set(payload["scores"]) != set(variants(view)):
        raise ValueError("Context row or policy mismatch")
    for item in payload["scores"].values():
        if set(item) != set(TASKS):
            raise ValueError("Missing response task")
        for a, b in zip(item["target"], item["next_reply"], strict=True):
            if len(a) != 2 or not all(math.isfinite(v) for v in (*a, b)):
                raise ValueError("Invalid score")
        if len(item["target"]) != len(ids):
            raise ValueError("Missing development scores")
    if set(payload["rules"]) != {str(x) for x in SPEC["model"]["budgets"]}:
        raise ValueError("Missing operating point")
    if any(v["membership"] != 0 for v in payload["rules"].values()):
        raise ValueError("Exploratory weights forbidden")


def freeze():
    index = json.loads(read_checked(DIR / "maptask_context_features.json", DATASET))
    for block, schema in index["blocks"].items():
        path = CACHE / block
        if checksum(path / "vocabulary.json") != schema["vocab"]:
            raise ValueError("Vocabulary changed")
        for key in ("train", *variants("none" if block == "current" else block)):
            if checksum(path / (key + ".bin")) != schema[key]["sha256"]:
                raise ValueError("Context matrix changed")
    for part in SPEC["split"]:
        if (
            checksum(WORK / part / "integrity.json") != CORPUS["parts"][part]["integrity"]
            or checksum(OUTPUT / (part + ".json")) != INDEX["parts"][part]["sha256"]
        ):
            raise ValueError("Changed input inventory")
    ids = [r["id"] for r in load_records("dev", labels=False)]
    scores = {}
    caps = {}
    for source, views in SPEC["models"].items():
        for view in views:
            arm = source + "/" + view
            path = FIT_DIR / (arm + ".json")
            payload = json.loads(path.read_bytes())
            check(arm, payload, ids)
            if checksum(path.with_suffix(".npz")) != payload["model"]:
                raise ValueError("Changed saved coefficients")
            scores[arm] = checksum(path)
            caps[arm] = [k for k, v in payload["fits"].items() if not v["success"]]
    code = ("context", "context_cache", "context_fit", "context_report", "open_stack", "open_report", "eval")
    return {
        "protocol": PIN,
        "features": DATASET,
        "scores": scores,
        "iteration_limit": caps,
        "code": {name: checksum(ROOT / "scripts" / ("maptask_" + name + ".py")) for name in code},
    }


def decode(target, rule):
    a, r = target
    center = max(0, a, r)
    pa, pr, other = (math.exp(v - center) for v in (a, r, 0))
    request = pr / (other + pa * rule["cost_request"])
    ack = pa / (other + pr * rule["cost_ack"])
    action = 1 if request > rule["cut_request"] else 0 if ack > rule["cut_ack"] else -1
    return r - a, pr / (pa + pr + other), action


def scored(rows, target, rule):
    values = [decode(logits, rule) for logits in target]
    ids = [r["id"] for r in rows]
    return [dict(zip(ids, col, strict=True)) for col in zip(*values, strict=True)]


def metrics(rows, subsets, values, conditional):
    rank_scores, posterior, actions = values
    references = {r["id"]: r for r in rows}
    output = counts(rows, actions)
    event = [{"id": r["id"], "r": int(r["target"] == 1)} for r in rows]
    output["request_auc"] = auc(event, posterior, "r")
    output["request_brier"] = sum((posterior[r["id"]] - r["r"]) ** 2 for r in event) / len(event)
    eligible = [r for r in rows if r["target"] is not None]
    return {
        "all": output,
        "binary": binary_summary(eligible, rank_scores, "target", 0),
        "matched": {k: paired(references, p, rank_scores, actions, conditional) for k, p in subsets.items()},
        "by_group": {
            k: counts([r for r in rows if r["group"] == k], actions)
            for k in sorted({r["group"] for r in rows})
        },
        "by_act": {
            k: counts([r for r in rows if r["act"] == k], actions) for k in sorted({r["act"] for r in rows})
        },
    }


def comparison(rows, pairs, a, b):
    strict = paired(rows, pairs, a[0], a[2], b[2])
    ranking = pair_summary(rows, pairs, a[0], b[0], 0)
    return {
        "strict_speaker": strict.get("speaker_delta"),
        "strict_group": strict.get("group_delta"),
        "rank_speaker": ranking.get("speaker_vs_baseline"),
        "rank_group": ranking.get("group_vs_baseline"),
    }


def secondary(rows, subsets, scores, base):
    ordered = {r["id"]: r for r in rows}
    eligible = [r for r in rows if r["next_reply"] is not None]
    answer = binary_summary(eligible, scores, "next_reply", 0)
    answer["matched"] = {k: pair_summary(ordered, p, scores, base, 0) for k, p in subsets.items()}
    return answer


def matches_changed(rows, subsets):
    data = json.loads(read_checked(OUTPUT / "dev.json", INDEX["parts"]["dev"]["sha256"]))
    H = data["histories"]
    out = {}
    for key in ("exact", "broad"):
        changed = {r["id"]: H[i] != H[j] for i, (r, j) in enumerate(zip(rows, data[key], strict=True))}
        out[key] = {
            k: {
                "any": sum(changed[a] or changed[b] for a, b in p),
                "both": sum(changed[a] and changed[b] for a, b in p),
            }
            for k, p in subsets.items()
        }
    return out


def run(lock_sha):
    lock = freeze()
    if encode(lock) != read_checked(LOCK, lock_sha):
        raise ValueError("Frozen context outputs changed")
    top = common_surfaces("target")
    reply_top = common_surfaces("next_reply")
    rows = load_records("dev")
    ids = [r["id"] for r in rows]
    by_id = {r["id"]: r for r in rows}
    subsets = pairs(rows, top)
    reply_sets = {
        name: match(rows, task="next_reply", ratio=ratio)
        for name, ratio in (("primary", None), ("duration", 1.25))
    }
    reply_sets["no_overlap"] = match([r for r in rows if not r["overlap_frames"]], task="next_reply")
    reply_sets["omit_top_2"] = match([r for r in rows if r["text"] not in reply_top], task="next_reply")
    baseline = CONFIG["baseline"]
    candidate = CONFIG["candidate"]
    budget = str(CONFIG["request_budget"])
    base = json.loads((FIT_DIR / (baseline + ".json")).read_bytes())
    reference = base["scores"]["dev"]
    base_actions = scored(rows, reference["target"], base["rules"][budget])[2]
    base_reply = dict(zip(ids, reference["next_reply"], strict=True))
    views = {}
    scores = {}
    curves = {}
    by_arm = {}
    for arm, digest in lock["scores"].items():
        data = json.loads(read_checked(FIT_DIR / (arm + ".json"), digest))
        by_arm[arm] = data["fits"]
        curves[arm] = {}
        for rate, rule in data["rules"].items():
            values = scored(rows, data["scores"]["dev"]["target"], rule)
            item = counts(rows, values[2])
            pair = paired(by_id, subsets["primary"], values[0], values[2])
            curves[arm][rate] = [
                pair["both_right"],
                pair["both_covered"],
                item["request_precision"],
                item["request_recall"],
                item["other_to_request"],
                item["nonrequest_to_request"],
                item["instruction_to_request"],
            ]
        for key, pred in data["scores"].items():
            name = arm if key == "dev" else arm + "/" + key
            values = scored(rows, pred["target"], data["rules"][budget])
            scores[name] = values
            views[name] = metrics(rows, subsets, values, base_actions)
            reply = dict(zip(ids, pred["next_reply"], strict=True))
            views[name]["next_reply"] = secondary(rows, reply_sets, reply, base_reply)
    tests = [
        (candidate, other)
        for other in (
            baseline,
            "text/full",
            "frames/full",
            "alpha157/gaps",
            "alpha157/history",
            candidate + "/exact",
            candidate + "/broad",
        )
    ]
    tests.extend(
        [
            ("text/full", "text/none"),
            ("text/full", "text/full/exact"),
            ("text/full", "text/full/broad"),
            ("frames/full", "text/full"),
            (baseline, "text/none"),
        ]
    )
    comparisons = {
        f"{a} minus {b}": comparison(by_id, subsets["primary"], scores[a], scores[b]) for a, b in tests
    }
    primary = views[candidate]
    context_gain = primary["matched"]["primary"]["speaker_delta"]
    exact = comparisons[f"{candidate} minus {candidate}/exact"]["strict_speaker"]["delta"]
    config = SPEC["criteria"]
    all_moves = primary["all"]
    checks = {
        "strict_gain": context_gain["delta"] >= config["min_strict_gain"],
        "speaker_ci": context_gain["ci95"][0] > config["speaker_delta_ci95_lower_above"],
        "precision": all_moves["request_precision"] >= config["min_request_precision"],
        "recall": all_moves["request_recall"] >= config["min_request_recall"],
        "false_request_rates": max(
            all_moves[k] for k in ("other_to_request", "nonrequest_to_request", "instruction_to_request")
        )
        <= config["max_each_false_request_rate"],
        "no_overlap": primary["matched"]["no_overlap"]["speaker_delta"]["delta"] > 0,
        "exact_swap": exact > 0,
    }
    path = OUTPUT / "metrics.json"
    save(
        path,
        encode(
            {
                "lock": lock_sha,
                "metrics": views,
                "comparisons": comparisons,
                "curves": curves,
                "optimization": by_arm,
            }
        ),
    )
    fields = (
        "request_precision",
        "request_recall",
        "other_to_request",
        "nonrequest_to_request",
        "instruction_to_request",
        "other_to_ack",
        "coverage",
        "risk",
        "request_auc",
        "request_brier",
    )
    pair_fields = ("both_right", "both_covered", "rank")
    matched = {
        key: {name: [m["matched"][key][f] for f in pair_fields] for name, m in views.items()}
        for key in subsets
    }
    expanded = {k: primary[k] for k in ("all", "binary", "matched", "next_reply")}
    expanded["by_act"] = {
        k: [v["n"], v["request_calls"], v["ack_calls"], v["abstentions"]]
        for k, v in primary["by_act"].items()
    }
    expanded["by_group"] = {
        k: [v["n"], v["request_precision"], v["request_recall"], v["other_to_request"]]
        for k, v in primary["by_group"].items()
    }
    return rounded(
        {
            "protocol": PIN,
            "lock": lock_sha,
            "part": "dev",
            "full_sha256": checksum(path),
            "candidate": candidate,
            "baseline": baseline,
            "budget": float(budget),
            "criteria": checks,
            "passes": all(checks.values()),
            "iteration_limit": lock["iteration_limit"],
            "max_scaled_gradient": max(
                v["max_abs_gradient"] for stats in by_arm.values() for v in stats.values()
            ),
            "swap_pairs_changed": matches_changed(rows, subsets),
            "primary": expanded,
            "by_act_columns": ["n", "request", "acknowledge", "abstain"],
            "by_group_columns": ["n", "request_precision", "request_recall", "other_to_request"],
            "pair_columns": pair_fields,
            "matched": matched,
            "all_columns": fields,
            "all": {name: [v["all"][k] for k in fields] for name, v in views.items()},
            "reply_columns": ["auc", "balanced_accuracy", "primary_rank", "both_right", "duration_rank"],
            "next_reply": {
                name: [
                    v["next_reply"]["auc"],
                    v["next_reply"]["balanced_accuracy"],
                    v["next_reply"]["matched"]["primary"]["rank_accuracy"],
                    v["next_reply"]["matched"]["primary"]["both_right"],
                    v["next_reply"]["matched"]["duration"]["rank_accuracy"],
                ]
                for name, v in views.items()
            },
            "comparisons": comparisons,
            "curves": curves,
            "curve_columns": ["both_right", "both_covered", *fields[:5]],
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--freeze", action="store_true")
    choice.add_argument("--lock-sha")
    args = parser.parse_args()
    if args.freeze:
        save(LOCK, encode(freeze()))
        print(checksum(LOCK))
    else:
        result = run(args.lock_sha)
        output = DIR / "maptask_context_dev.json"
        save(output, encode(result))
        print(checksum(output))
        print(result["criteria"])
        print(result["primary"]["all"])
        print(result["primary"]["matched"]["primary"])
