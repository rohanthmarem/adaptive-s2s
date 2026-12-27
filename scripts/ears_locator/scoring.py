from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace

import numpy as np

from scripts import ears_protocol as shared
from scripts.ears_focus_data import EXPECTED, digest, encode, immutable
from scripts.ears_focus_decode import ROLES
from scripts.ears_focus_recount import intervals
from scripts.ears_focus_recount.__main__ import RESULTS, owned_targets
from scripts.ears_locator.analysis import quantiles
from scripts.ears_locator.replay import EXTRA, ROWS, SEAL, TASKS
from scripts.ears_locator.search import ARMS

CI = {"seed": 12271155, "draws": 10000, "percentiles": [2.5, 97.5]}


def complete(row, arm):
    spans = row["intervals_ms"][arm]
    if not all(spans):
        return False
    if row["task"] == "emphasis_clip":
        return True
    order = sorted(spans)
    return all(a[1] <= b[0] for a, b in zip(order, order[1:]))


def coverage(rows, arm):
    named = [r for r in rows if r["task"] in TASKS]
    if not named:
        return {}
    durations, offsets = [], []
    reference = candidate = overlaps = added = lost = 0
    for r in named:
        current, tested = r["intervals_ms"]["current"], r["intervals_ms"][arm]
        baseline, recovered = complete(r, "current"), complete(r, arm)
        reference += baseline
        candidate += recovered
        added += recovered and not baseline
        lost += baseline and not recovered
        overlaps += all(tested) and not recovered
        for a, b in zip(current, tested, strict=True):
            if b:
                durations.append(b[1] - b[0])
                if a:
                    offsets.append(abs(sum(a) - sum(b)) / 2)
    return {"named": len(named), "current_complete": reference, "complete": candidate,
            "gained": added, "lost": lost, "overlapping_options": overlaps,
            "span_ms": quantiles(durations), "common_center_change_ms": quantiles(offsets)}


def evaluate(rows):
    assignments = {}
    groups = np.asarray([assignments.setdefault(r["cluster"], len(assignments)) for r in rows])
    roles = ROLES + EXTRA if all(r["task"] in TASKS for r in rows) else ROLES
    result, hits = {}, {}
    for arm in ARMS:
        counts = {}
        choices = [r["decisions"][arm if r["task"] in TASKS else "current"] for r in rows]
        for role in roles:
            votes = [x[role] for x in choices]
            correct = np.array([v["index"] == r["truth"] for v, r in zip(votes, rows, strict=True)], int)
            fallback = [v["fallback"] for v in votes]
            softer = [1. / r["options"] if reason else int(hit)
                      for hit, reason, r in zip(correct, fallback, rows, strict=True)]
            counts[role] = {"correct": int(correct.sum()), "fallback": sum(map(bool, fallback)),
                            "uniform_fallback_correct": sum(softer)}
            hits[arm, role] = correct
        result[arm] = {"roles": counts, "coverage": coverage(rows, arm)}
    effects = {}
    for arm in ARMS:
        primary = hits[arm, "primary"]
        effects[arm + "_vs_current"] = primary - hits["current", "primary"]
        effects[arm + "_vs_lexical"] = primary - hits[arm, "lexical"]
        effects[arm + "_vs_shifted"] = primary - hits[arm, "shifted"]
        effects[arm + "_vs_matched_timing"] = primary - hits[arm, "matched_timing"]
    for arm in ("exact", "phones", "text", "duration"):
        effects["checked_vs_" + arm] = hits["checked", "primary"] - hits[arm, "primary"]
    effects["binding_plus_lexical_change"] = hits["checked", "lexical"] - hits["current", "lexical"]
    effects["change_beyond_lexical"] = effects["checked_vs_current"] - effects["binding_plus_lexical_change"]
    limits = intervals(groups, np.stack(list(effects.values()), axis=1), CI)
    paired = {}
    for (name, diff), bounds in zip(effects.items(), limits, strict=True):
        paired[name] = {"delta_correct": int(diff.sum()), "delta_rate": float(diff.mean()), "ci95": bounds,
                        "rows_better": int((diff > 0).sum()), "rows_worse": int((diff < 0).sum())}
    return {"n": len(rows), "pcm_components": len(assignments), "arms": result, "paired": paired}


def score():
    rows = [json.loads(line) for line in ROWS.read_bytes().splitlines()]
    targets = owned_targets()
    if (len(rows) != len(targets) or {tuple(r["key"]) for r in rows} != set(targets)
            or Counter(r["task"] for r in rows) != EXPECTED):
        raise ValueError("Unexpected label or row scope")
    groups = shared.clusters([SimpleNamespace(clips=r["pcm"] or [tuple(r["key"])]) for r in rows])
    for r, group in zip(rows, groups, strict=True):
        r["cluster"] = group
        r["truth"] = targets[tuple(r["key"])]
        if type(r["truth"]) is not int or not 0 <= r["truth"] < r["options"]:
            raise ValueError("Invalid answer")
    named = [r for r in rows if r["task"] in TASKS]
    masks = {"all_600": rows, "named_266": named, **{t: [r for r in named if r["task"] == t] for t in TASKS},
             "current_complete": [r for r in named if complete(r, "current")],
             "current_incomplete": [r for r in named if not complete(r, "current")]}
    report = {k: evaluate(v) for k, v in masks.items()}
    published = json.loads(RESULTS.read_bytes())["parts"]["focus"]
    original = published["summary"]["arms"]
    counted = report["all_600"]["arms"]["current"]["roles"]
    if any(original[r]["correct"] != counted[r]["correct"] for r in ROLES):
        raise ValueError("Released totals failed to reproduce")
    for task in TASKS:
        counts = report[task]["arms"]["current"]["roles"]
        if any(published["tasks"][task]["arms"][r]["correct"] != counts[r]["correct"] for r in ROLES):
            raise ValueError("Task total mismatch")
    details = ROWS.with_name("scores.json")
    immutable(details, encode(report))
    summary = {}
    for name, group in report.items():
        arms = group["arms"]
        roles = list(arms["current"]["roles"])
        summary[name] = {
            "n": group["n"], "pcm_components": group["pcm_components"], "role_order": roles,
            "correct": {a: [s["roles"][r]["correct"] for r in roles] for a, s in arms.items()},
            "fallback": {a: [s["roles"][r]["fallback"] for r in roles] for a, s in arms.items()},
            "uniform_fallback_primary": {a: s["roles"]["primary"]["uniform_fallback_correct"]
                                         for a, s in arms.items()},
            "coverage": {a: s["coverage"] for a, s in arms.items()} if name == "named_266" else {
                a: {k: v for k, v in s["coverage"].items() if not k.endswith("_ms")} for a, s in arms.items()
            },
            "paired": {k: v for k, v in group["paired"].items()
                       if k.startswith("checked_") or k.endswith("_vs_current")
                       or k in {"change_beyond_lexical", "binding_plus_lexical_change"}},
        }
    return {"seal": digest(SEAL), "exploratory": True, "full_table": digest(details), "cohorts": summary}
