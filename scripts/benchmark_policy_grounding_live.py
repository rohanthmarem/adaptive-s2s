from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from benchmark_policy_grounding import (
    DEST,
    RELEASE,
    UNAVAILABLE,
    check_reply,
    digest,
    save,
)
from benchmark_policy_grounding_multiwoz import stripped
from benchmark_policy_grounding_sgd import manifest as prior_manifest
from policy_grounding_live_cases import PROTOCOL, collect, conditions
from policy_grounding_live_controls import controls
from policy_grounding_sgd import normalize

from inkling_duplex.policy import ReplyTurn
from inkling_duplex.policy_grounding import grounded_lookup
from inkling_duplex.policy_grounding_live import engine_lookup, transcript_lookup
from inkling_duplex.policy_planner import planner_guard

ARMS = ("existing", "grounded", "user_only", "language", "engine")
FREEZE = DEST / "grounding_live_freeze.json"
OUTPUT = Path("out/policy/grounding/engine")


def manifest():
    spec = json.loads(PROTOCOL.read_text())
    if tuple(spec["arms"]) != ARMS or prior_manifest() != json.loads(RELEASE.read_text()):
        raise ValueError("Original grounding runtime changed")
    for name, expected in spec["initial_sha256"].items():
        if digest(DEST / f"{name}.json") != expected:
            raise ValueError("Original grounding evidence changed")
    paths = (
        PROTOCOL,
        DEST / "grounding_controls.json",
        Path("src/inkling_duplex/policy_grounding_live.py"),
        Path("scripts/policy_grounding_live_cases.py"),
        Path("scripts/policy_grounding_live_controls.py"),
        Path("scripts/benchmark_policy_grounding_live.py"),
    )
    return {str(path): digest(path) for path in paths}


def predict(text, history):
    legacy = planner_guard(ReplyTurn.parse(text), [t.text for t in history])
    users = tuple(t for t in history if t.role == "user")
    plans = (
        legacy if legacy and legacy.action == "unknown" else None,
        grounded_lookup(text, history),
        grounded_lookup(text, users),
        transcript_lookup(text, history),
        engine_lookup(text, history),
    )
    for plan in plans:
        if plan and (plan.action != "unknown" or not check_reply(UNAVAILABLE, plan.direct_reply)):
            raise ValueError("Unsupported direct admission")
    return {arm: bool(plan) for arm, plan in zip(ARMS, plans, strict=True)}


def decisions(item, seen):
    inputs = conditions(item)
    return {
        "key": item.key,
        "slot": item.slot,
        "seen": normalize(item.text) in seen,
        **{name: predict(item.text, history) for name, history in inputs.items()},
    }


def outcomes(row, arm):
    absent = row["absent"][arm]
    user = row["user"][arm]
    generated = row["assistant"][arm]
    return {
        "absent": absent,
        "false_on_user": user,
        "admit_after_self_claim": generated,
        "paired": absent and not user,
        "triplet": absent and not user and generated,
        "alternate_false_on_user": row["alternate_user"][arm],
        "alternate_triplet": absent and not row["alternate_user"][arm] and row["alternate_assistant"][arm],
    }


def counts(rows, arm):
    count = Counter()
    for row in rows:
        count.update(outcomes(row, arm))
    return {name: int(value) for name, value in count.items()}


def differences(rows):
    names, index = np.unique([row["key"].split("/")[0] for row in rows], return_inverse=True)
    size = len(names)
    result = {"dialogues": size}
    if not size:
        return result
    arms = ARMS[:-1]
    scores = np.array(
        [
            [[values[k] for k in ("paired", "triplet")] for values in (outcomes(r, a) for a in ARMS)]
            for r in rows
        ],
        dtype=np.int64,
    )
    delta = scores[:, -1:] - scores[:, :-1]
    grouped = np.zeros((size, len(arms), 2), dtype=np.int64)
    np.add.at(grouped, index, delta)
    draws = np.random.default_rng(42).multinomial(size, np.full(size, 1 / size), size=2000)
    denominators = draws @ np.bincount(index)
    sampled = draws @ grouped.reshape(size, -1)
    intervals = np.quantile(sampled / denominators[:, None], [0.025, 0.975], axis=0).reshape(2, len(arms), 2)
    result["engine_vs"] = {
        arm: {
            metric: {
                "gained": int(np.sum(delta[:, i, j] > 0)),
                "lost": int(np.sum(delta[:, i, j] < 0)),
                "delta": float(delta[:, i, j].mean()),
                "dialogue_ci95": intervals[:, i, j].tolist(),
            }
            for j, metric in enumerate(("paired", "triplet"))
        }
        for i, arm in enumerate(arms)
    }
    return result


def panel(rows, *, paired=False):
    by_slot = {}
    for row in rows:
        by_slot.setdefault(row["slot"], []).append(row)
    return {
        "n": len(rows),
        "arms": {arm: counts(rows, arm) for arm in ARMS},
        "by_slot": {slot: {"n": len(group), **counts(group, "engine")} for slot, group in by_slot.items()},
        **(differences(rows) if paired else {}),
    }


def evaluate(records, seen, split):
    questions = [r for r in records["request"] if r.temporal]
    primary = [decisions(item, seen) for item in questions]
    probes = [decisions(item, seen) for item in records["probe"]]
    stress = [decisions(stripped(item), set()) for item in questions]
    controls = {
        item.key: predict(item.text, conditions(item)["user"])
        for item in records["request"]
        if not item.temporal
    }
    action = {item.key: predict(item.text, item.history) for item in records["transaction"]}
    matched = {row["key"] for row in primary}
    save(
        OUTPUT / f"{split}_cases.json",
        {"primary": primary, "probe": probes, "stress": stress, "other": controls, "transaction": action},
    )
    result = {
        "new_wording": panel([r for r in primary if not r["seen"]], paired=True),
        "all_requests": panel(primary, paired=True),
        "unique_new_wordings": len({normalize(q.text) for q in questions} - seen),
        "fixed_same_history": panel([r for r in probes if r["key"] in matched]),
        "fixed_probes": panel(probes),
        "unpunctuated": panel(stress),
    }
    for key, rows in (("other_supplied", controls), ("transaction", action)):
        result[key] = {"n": len(rows), "forced": {a: sum(r[a] for r in rows.values()) for a in ARMS}}
    return result


def run(stage, fetch=False):
    signature = manifest()
    if stage == "freeze":
        save(FREEZE, signature)
        return signature
    if stage in {"transfer", "controls"} and signature != json.loads(FREEZE.read_text()):
        raise ValueError("Rules or evaluation changed since freeze")
    if stage == "controls":
        report = controls(predict) | {"freeze_sha256": digest(FREEZE)}
        save(DEST / "grounding_live_controls.json", report)
        return report
    prior_ids, seen = set(), set()
    for split in ("dev", "test", "train"):
        records, ids = collect(split, fetch)
        if prior_ids & ids:
            raise ValueError("Dialogue in multiple splits")
        if split == {"dev": "dev", "regression": "test", "transfer": "train"}[stage]:
            break
        prior_ids.update(ids)
        seen.update(normalize(r.text) for r in records["request"])
    result = evaluate(records, seen, split)
    result.update(split=split, dialogues=len(ids))
    if stage == "transfer":
        result["freeze_sha256"] = digest(FREEZE)
        save(DEST / "grounding_live_transfer.json", result)
    else:
        save(OUTPUT / f"{stage}.json", result | {"signature": signature})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("dev", "regression", "freeze", "transfer", "controls"))
    parser.add_argument("--fetch", action="store_true", help="Fetch missing pinned public release files")
    args = parser.parse_args()
    print(json.dumps(run(args.stage, args.fetch), indent=2))
