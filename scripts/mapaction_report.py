from __future__ import annotations

import argparse
import json
import math
from time import perf_counter

from scripts.mapaction_data import (
    ACTS,
    CACHE,
    DIR,
    FOLDS,
    LOCK,
    OUT,
    PIN,
    PINS,
    SOURCE,
    SPEC,
    code,
    report,
    rows,
    score_path,
)
from scripts.maptask_context_report import FIT_DIR, scored
from scripts.maptask_context_report import LOCK as OLD_LOCK
from scripts.maptask_download import checksum, read_checked, save
from scripts.maptask_eval import auc, binary_summary, match, pair_summary
from scripts.maptask_open_report import counts, paired, pairs
from scripts.maptask_report import common_surfaces, encode, rounded

INPUTS = "80bccb28300e5f9017d7c2e662ce4577432608f2d2e16bfa83f54b8eb1f5fcfa"
MAIN = str(SPEC["calibration"]["main"])
SETTINGS = {str(v) for v in SPEC["calibration"]["request_precision_targets"]} | {"unit"}
VARIANTS = ("dev", "reversed", "ticks", "exact", "history_exact", "history_broad")
PROGRAMS = ("mapaction_fit", "mapaction_design", "mapaction_model", "mapaction_calibrate")


def finite(seq, n, low=None, high=None):
    if len(seq) != n or not all(
        math.isfinite(v) and (low is None or v >= low) and (high is None or v <= high) for v in seq
    ):
        raise ValueError("Invalid prediction vector")


def verify(arm, data, ids):
    if data["protocol"] != PIN or data["inputs"] != INPUTS or data["code"] != code(PROGRAMS):
        raise ValueError("Unrecognized model version")
    if data["arm"] != arm or ids != data["ids"] or set(data["rules"]) != SETTINGS:
        raise ValueError("Incorrect task or row order")
    n = len(ids)
    expected = set(VARIANTS) if arm == "full" else {"dev"}
    if set(data["scores"]) != expected or set(data["seeds"]) != {str(k) for k in SPEC["model"]["seeds"]}:
        raise ValueError("Unregistered ablations")
    if set(data["files"]) != {str(q) for q in FOLDS}:
        raise ValueError("Missing held fold")
    for q in FOLDS:
        record = data["files"][str(q)]
        path = score_path(arm, q)
        if (
            checksum(path) != record["scores"]
            or checksum(path.with_suffix(".weights.npz")) != record["weights"]
        ):
            raise ValueError("Model or raw scores changed")
        if len(record["loss"]) != len(SPEC["model"]["seeds"]):
            raise ValueError("Missing seed")
        for trace in record["loss"]:
            finite(trace, SPEC["model"]["epochs"], 0)
    for kind, state in data["scores"].items():
        finite(state["posterior"], n, 0, 1)
        finite(state["choice"], n)
        finite(state["reply"], n)
        if set(state["actions"]) != (SETTINGS if kind == "dev" else {MAIN}):
            raise ValueError("Missing operating point")
        for action in state["actions"].values():
            finite(action, n, -1, 1)
    for item in data["seeds"].values():
        finite(item["choice"], n)
        finite(item["reply"], n)
        finite(item["actions"], n, -1, 1)
    finite(data["heads"]["coarse"], n, 0, 2)
    finite(data["heads"]["auxiliary"], n, -1 if arm == "direct" else 0, -1 if arm == "direct" else 12)


def freeze():
    table = json.loads(read_checked(SOURCE, INPUTS))
    if table["protocol"] != PIN or table["code"] != code(table["code"]):
        raise ValueError("Audio recipe changed")
    for part, inventory in table["parts"].items():
        if part not in SPEC["parts"]:
            raise ValueError("Disallowed data")
        for name, digest in inventory["files"].items():
            if checksum(CACHE / part / name) != digest:
                raise ValueError("Audio basis changed")
    for q, inventory in table["folds"].items():
        for key in ("center", "transform"):
            if checksum(CACHE / f"{key}{q}.npy") != inventory[key]:
                raise ValueError("Projection changed")
    if checksum(OUT / "controls.json") != table["controls"]:
        raise ValueError("Donor assignment changed")
    ids = [r["id"] for r in rows("dev")]
    files = {}
    for arm in SPEC["arms"]:
        path = OUT / "predictions" / (arm + ".json")
        payload = json.loads(path.read_bytes())
        verify(arm, payload, ids)
        files[arm] = checksum(path)
        del payload
    return {
        "protocol": PIN,
        "inputs": INPUTS,
        "scores": files,
        "code": code(
            (
                *PROGRAMS,
                "mapaction_report",
                "maptask_open_report",
                "maptask_context_report",
                "maptask_eval",
                "maptask_report",
            )
        ),
    }


def indexed(ids, values):
    return dict(zip(ids, values, strict=True))


def mapped(ids, data):
    return (indexed(ids, data["choice"]), indexed(ids, data["actions"][MAIN]), indexed(ids, data["reply"]))


def baseline(items):
    ids = [r["id"] for r in items]
    lock = json.loads(read_checked(OLD_LOCK, PINS["previous_lock"]))
    arm = "alpha157/full"
    record = json.loads(read_checked(FIT_DIR / (arm + ".json"), lock["scores"][arm]))
    if record["ids"] != ids:
        raise ValueError("Previous rows changed")
    prior = record["scores"]["dev"]
    choice, posterior, actions = scored(items, prior["target"], record["rules"]["0.06"])
    return (choice, actions, indexed(ids, prior["next_reply"])), posterior


def matched(items, task):
    omit = common_surfaces(task)
    if task == "target":
        return pairs(items, omit)
    return {
        "primary": match(items, task=task),
        "duration": match(items, task=task, ratio=1.25),
        "no_overlap": match([r for r in items if not r["overlap_frames"]], task=task),
        "dialogue": match(items, task=task, fields=("text", "speaker", "role", "dialogue")),
        "omit_top_2": match([r for r in items if r["text"] not in omit], task=task),
    }


def measure(items, by_id, subsets, score, posterior):
    choice, actions, reply = score
    result = counts(items, actions)
    result["true_request"] = sum(actions[r["id"]] == 1 and r["target"] == 1 for r in items)
    if posterior is not None:
        events = [{"id": r["id"], "value": int(r["target"] == 1)} for r in items]
        result["request_auc"] = auc(events, posterior, "value")
        result["brier"] = sum((posterior[r["id"]] - r["value"]) ** 2 for r in events) / len(events)
    eligible = [r for r in items if r["next_reply"] is not None]
    binary = binary_summary(eligible, reply, "next_reply", 0)
    return {
        "all": result,
        "matched": {k: paired(by_id, p, choice, actions) for k, p in subsets["target"].items()},
        "reply": binary,
        "reply_matched": {
            k: pair_summary(by_id, p, reply, None, 0) for k, p in subsets["next_reply"].items()
        },
        "per_act": {a: counts([r for r in items if r["act"] == a], actions) for a in ACTS},
        "per_group": {
            g: counts([r for r in items if r["group"] == g], actions)
            for g in sorted({r["group"] for r in items})
        },
    }


def compare(by_id, examples, reply_examples, a, b):
    diff = paired(by_id, examples, a[0], a[1], b[1])
    rank = pair_summary(by_id, examples, a[0], b[0], 0)
    reply = pair_summary(by_id, reply_examples, a[2], b[2], 0)
    return {
        key: {
            "strict": diff[key + "_delta"],
            "choice": rank.get(key + "_vs_baseline"),
            "reply": reply.get(key + "_vs_baseline"),
        }
        for key in ("speaker", "group")
    }


def simple(items, by_id, examples, actions, choice):
    overall = counts(items, actions)
    paired_result = paired(by_id, examples, choice, actions)
    return [paired_result[k] for k in ("both_right", "both_covered", "rank")] + [
        overall[k]
        for k in (
            "request_precision",
            "request_recall",
            "other_to_request",
            "instruction_to_request",
            "other_to_ack",
        )
    ]


def heads(items, outputs):
    target = [2 if r["target"] is None else r["target"] for r in items]
    act = [ACTS.index(r["act"]) for r in items]
    return {
        "coarse_accuracy": sum(a == b for a, b in zip(target, outputs["coarse"], strict=True)) / len(items),
        "auxiliary_accuracy": None
        if outputs["auxiliary"][0] < 0
        else sum(a == b for a, b in zip(act, outputs["auxiliary"], strict=True)) / len(items),
    }


def evaluate(digest):
    lock = freeze()
    if read_checked(LOCK, digest) != encode(lock):
        raise ValueError("Score seal changed")
    items = rows("dev", revealed=True)
    ids = [r["id"] for r in items]
    by_id = {r["id"]: r for r in items}
    subsets = {task: matched(items, task) for task in ("target", "next_reply")}
    targets = subsets["target"]["primary"]
    replies = subsets["next_reply"]["primary"]
    table = json.loads(read_checked(SOURCE, INPUTS))
    controls = json.loads(read_checked(OUT / "controls.json", table["controls"]))
    import array

    f = CACHE / "dev" / "lengths.npy"
    if checksum(f) != table["parts"]["dev"]["files"]["lengths.npy"]:
        raise ValueError("Lengths changed")
    ticks = array.array("i", f.read_bytes()[-4 * len(ids) :])
    lens = indexed(ids, ticks)
    for subsets_for_task in subsets.values():
        subsets_for_task["multi_tick"] = [
            (a, b) for a, b in subsets_for_task["primary"] if min(lens[a], lens[b]) > 1
        ]
    old, posterior = baseline(items)
    stats = {"previous": measure(items, by_id, subsets, old, posterior)}
    scores = {"previous": old}
    curves = {}
    auxiliary = {}
    oof = {}
    for arm, sha in lock["scores"].items():
        data = json.loads(read_checked(OUT / "predictions" / (arm + ".json"), sha))
        auxiliary[arm] = heads(items, data["heads"])
        oof[arm] = data["rules"][MAIN]
        for name, section in data["scores"].items():
            key = arm if name == "dev" else arm + "/" + name
            current = mapped(ids, section)
            overview = measure(items, by_id, subsets, current, indexed(ids, section["posterior"]))
            stats[key] = overview
            if arm == "full":
                scores[key] = current
            if name == "dev":
                curves[arm] = {
                    k: simple(items, by_id, targets, indexed(ids, v), current[0])
                    for k, v in section["actions"].items()
                }
            if key != "full":
                overview["full_minus_arm"] = compare(by_id, targets, replies, scores["full"], current)
        for seed, values in data["seeds"].items():
            curves[arm]["seed_" + seed] = simple(
                items, by_id, targets, indexed(ids, values["actions"]), indexed(ids, values["choice"])
            )
    full = scores["full"]
    stats["previous"]["full_minus_arm"] = compare(by_id, targets, replies, full, old)
    swap = {}
    for name in ("ticks", "exact", "history_exact", "history_broad"):
        actual = indexed(ids, controls["changed"][name])
        p = [(a, b) for a, b in targets if actual[a] and actual[b]]
        alt = scores["full/" + name]
        swap[name] = {
            "both_changed": len(p),
            "either_changed": sum(actual[a] or actual[b] for a, b in targets),
            "original": paired(by_id, p, full[0], full[1], alt[1]),
            "changed": paired(by_id, p, alt[0], alt[1]),
        }
    summary = stats["full"]["all"]
    criteria = SPEC["primary"]
    gains = stats["previous"]["full_minus_arm"]["speaker"]["strict"]
    checks = {
        "strict_gain": gains["delta"] >= criteria["min_gain"],
        "positive_speaker_ci": gains["ci95"][0] > 0,
        "precision": (summary["request_precision"] or 0) >= criteria["min_precision"],
        "recall": summary["request_recall"] >= criteria["min_recall"],
        "false_requests": max(
            summary[k] for k in ("other_to_request", "nonrequest_to_request", "instruction_to_request")
        )
        <= criteria["max_each_false_request"],
        "false_ack": summary["other_to_ack"] <= criteria["max_other_ack"],
    }
    body = {
        "full": stats,
        "sensitivity": curves,
        "swaps": swap,
        "held_train": oof,
        "head_accuracy": auxiliary,
        "checks": checks,
        "passes": all(checks.values()),
        "lock": digest,
    }
    full_path = OUT / "metrics.json"
    save(full_path, encode(body))
    return compact(body, checksum(full_path))


def compact(body, digest):
    stats = body["full"]
    primary = stats["full"]
    columns = (
        "request_precision",
        "request_recall",
        "other_to_request",
        "nonrequest_to_request",
        "instruction_to_request",
        "other_to_ack",
        "coverage",
        "risk",
        "request_auc",
        "brier",
        "true_request",
        "request_calls",
    )
    pair_fields = ("n", "both_right", "both_covered", "rank", "both_wrong")
    reply_fields = ("pairs", "both_right", "rank_accuracy")
    out = {k: v for k, v in body.items() if k not in ("full", "held_train")}
    out.update(
        {
            "full_sha": digest,
            "protocol": PIN,
            "primary": primary["all"],
            "all_columns": columns,
            "all": {k: [m["all"][f] for f in columns] for k, m in stats.items()},
            "matched_columns": pair_fields,
            "matched": {
                name: {k: [m["matched"][name][f] for f in pair_fields] for k, m in stats.items()}
                for name in primary["matched"]
            },
            "reply_columns": reply_fields,
            "reply": {k: m["reply"] for k, m in stats.items()},
            "reply_matched": {
                name: {k: [m["reply_matched"][name].get(f) for f in reply_fields] for k, m in stats.items()}
                for name in primary["reply_matched"]
            },
            "sensitivity_columns": [
                "both_right",
                "both_covered",
                "rank",
                "request_precision",
                "request_recall",
                "other_to_request",
                "instruction_to_request",
                "other_to_ack",
            ],
            "train_selection": body["held_train"],
            "per_act_columns": ["n", "request_calls", "ack_calls", "abstentions"],
            "per_act": {
                k: [m[f] for f in ("n", "request_calls", "ack_calls", "abstentions")]
                for k, m in primary["per_act"].items()
            },
            "by_group": primary["per_group"],
            "full_minus_comparison": {k: m["full_minus_arm"] for k, m in stats.items() if k != "full"},
        }
    )
    return rounded(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--lock-sha")
    args = parser.parse_args()
    start = perf_counter()
    if args.freeze:
        save(LOCK, encode(freeze()))
        report(start, sha256=checksum(LOCK))
    else:
        result = evaluate(args.lock_sha)
        destination = DIR / "mapaction_dev.json"
        save(destination, encode(result))
        report(
            start,
            sha256=checksum(destination),
            checks=result["checks"],
            pair=result["matched"]["primary"]["full"],
            all=result["all"]["full"],
        )
