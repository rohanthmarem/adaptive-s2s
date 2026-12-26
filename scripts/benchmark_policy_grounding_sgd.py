from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from benchmark_policy_grounding import (
    DEST,
    FREEZE,
    RELEASE,
    UNAVAILABLE,
    check_reply,
    digest,
    save,
    sources,
)
from benchmark_policy_grounding import PROTOCOL as BASE_PROTOCOL
from policy_grounding_sgd import DATA, PROTOCOL, TRANSFER, collect, normalize

from inkling_duplex.policy import ReplyTurn
from inkling_duplex.policy_grounding import _lookup, grounded_lookup
from inkling_duplex.policy_planner import planner_guard

ARMS = ("existing", "contextual", "schedule", "strict")
PREVIOUS = DEST / "grounding_sgd_freeze.json"
PREVIOUS_RESULT = DEST / "grounding_sgd_test.json"


def manifest():
    source = json.loads(PROTOCOL.read_text())
    parent = json.loads(FREEZE.read_text())
    if source["runtime_sha256"] != parent["src/inkling_duplex/policy_grounding.py"]:
        raise ValueError("Wrong initial policy")
    transfer = json.loads(TRANSFER.read_text())
    previous = json.loads(PREVIOUS.read_text())
    if (
        digest(PROTOCOL) != transfer["design_sha256"]
        or digest(PREVIOUS) != transfer["previous_freeze_sha256"]
        or digest(PREVIOUS_RESULT) != transfer["previous_results_sha256"]
        or previous["synthetic"]["src/inkling_duplex/policy_grounding.py"]
        != transfer["previous_runtime_sha256"]
        or transfer["arms"] != list(ARMS)
    ):
        raise ValueError("Changed original dialogue evaluation")
    files = (
        PROTOCOL,
        TRANSFER,
        Path("scripts/policy_grounding_sgd.py"),
        Path("scripts/benchmark_policy_grounding_sgd.py"),
    )
    return {
        "parent_sha256": digest(FREEZE),
        "synthetic": sources(json.loads(BASE_PROTOCOL.read_text())),
        "dialogues": {str(p): digest(p) for p in files},
    }


def predict(text, history):
    guard = planner_guard(ReplyTurn.parse(text), [t.text for t in history])
    existing = guard if guard and guard.action == "unknown" else None
    contextual = _lookup(text, history, version="contextual")
    schedule = _lookup(text, history, version="schedule")
    answers = (existing, contextual, schedule, grounded_lookup(text, history))
    for plan in answers:
        if plan and (plan.action != "unknown" or not check_reply(UNAVAILABLE, plan.direct_reply)):
            raise ValueError("Direct reply failed the archived admission check")
    return {k: bool(p) for k, p in zip(ARMS, answers, strict=True)}


def observe(item, seen):
    return {
        "key": item.key,
        "service": item.service,
        "slot": item.slot,
        "seen": normalize(item.text) in seen,
        "absent": predict(item.text, item.prior(False)) if item.temporal else {},
        "supplied": predict(item.text, item.prior(True)),
    }


def outcomes(rows, arm):
    cleared = [r["absent"][arm] and not r["supplied"][arm] for r in rows]
    return np.asarray(cleared, dtype=np.int64)


def changes(rows, arm, candidate):
    delta = outcomes(rows, candidate) - outcomes(rows, arm)
    names, index = np.unique([r["key"].split("/")[0] for r in rows], return_inverse=True)
    n = len(names)
    draws = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=2000)
    totals = draws @ np.bincount(index)
    rates = (draws @ np.bincount(index, weights=delta)) / totals
    return {
        "dialogues": n,
        "gained": int(sum(delta > 0)),
        "lost": int(sum(delta < 0)),
        "paired_delta": float(delta.mean()),
        "dialogue_ci95": np.quantile(rates, [0.025, 0.975]).tolist(),
    }


def panel(rows, candidate):
    if not rows:
        return {"n": 0}
    by_service = defaultdict(list)
    for row in rows:
        by_service[row["service"]].append(row)
    return {
        "n": len(rows),
        "service_slots": dict(Counter(r["service"] + "/" + r["slot"] for r in rows)),
        candidate + "_by_service": {
            key: {
                "n": len(group),
                "both_correct": int(outcomes(group, candidate).sum()),
                "false_abstentions": sum(r["supplied"][candidate] for r in group),
            }
            for key, group in by_service.items()
        },
        "arms": {
            arm: {
                "admissions": sum(r["absent"][arm] for r in rows),
                "false_abstentions": sum(r["supplied"][arm] for r in rows),
                "both_correct": int(outcomes(rows, arm).sum()),
            }
            for arm in ARMS[: ARMS.index(candidate) + 1]
        },
        candidate + "_vs": {arm: changes(rows, arm, candidate) for arm in ARMS[: ARMS.index(candidate)]},
    }


def evaluate(split, cases, stats, seen, candidate="strict"):
    rows = [observe(r, seen) for r in cases]
    time = [r for r in rows if r["absent"]]
    controls = [r for r in rows if not r["absent"]]
    save(DATA / f"{split}_decisions.json", rows)
    result = {
        "selection": stats,
        "all_time": panel(time, candidate),
        "novel_time": panel([r for r in time if not r["seen"]], candidate) if split != "dev" else None,
        "other_supplied": {
            "n": len(controls),
            "false_abstentions": {
                arm: sum(r["supplied"][arm] for r in controls) for arm in ARMS[: ARMS.index(candidate) + 1]
            },
        },
    }
    if candidate == "strict":
        wordings = {normalize(r.text) for r in cases if r.temporal}
        result["all_time"]["unique_wordings"] = len(wordings)
        if split != "dev":
            result["novel_time"]["unique_wordings"] = len(wordings - seen)
    return result


def run(stage, fetch):
    inputs = manifest()
    if stage == "freeze":
        save(RELEASE, inputs)
        return inputs
    if stage in ("test", "transfer") and inputs != json.loads(RELEASE.read_text()):
        raise ValueError("Changed candidate or test construction after freeze")
    cases, stats = collect("dev", fetch)
    seen = set()
    if stage in ("test", "transfer"):
        seen = {normalize(r.text) for r in cases}
        cases, stats = collect("test", fetch)
        prior = evaluate("test", cases, stats, seen, "schedule") | {"freeze_sha256": digest(PREVIOUS)}
        if prior != json.loads(PREVIOUS_RESULT.read_text()):
            raise ValueError("Earlier frozen test decisions changed")
    if stage == "transfer":
        seen.update(normalize(r.text) for r in cases)
        cases, stats = collect("train", fetch)
    result = evaluate(stage, cases, stats, seen)
    if stage == "transfer":
        result["freeze_sha256"] = digest(RELEASE)
        save(DEST / "grounding_transfer.json", result)
    else:
        save(DATA / f"{stage}_regression.json", result | {"inputs": inputs})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("dev", "freeze", "test", "transfer"))
    parser.add_argument("--fetch", action="store_true", help="Fetch missing release JSON files from GitHub")
    args = parser.parse_args()
    print(json.dumps(run(args.stage, args.fetch), indent=2))
