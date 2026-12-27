from __future__ import annotations

import json
import re
from collections import Counter
from hashlib import sha256
from zipfile import ZipFile

import numpy as np
from reasoning_floor_data import ARCHIVE, digest, words

from .reasoning_floor_time_controls import decisions, feedback
from .reasoning_floor_time_data import (
    BINS,
    LOCK,
    RESULT,
    History,
    activity,
    anchors,
    answer,
    gold,
    split,
)
from .reasoning_floor_time_evidence import ARMS, META, TRUTH, recent_actor
from .reasoning_floor_time_fit import EVALUATION, check_lock
from .reasoning_floor_time_guard import HOME
from .reasoning_floor_time_heads import FORECAST
from .reasoning_floor_time_metrics import (
    COLUMNS,
    CONCISE,
    diagnostics,
    matched,
    paired_change,
    selected,
    summary,
)
from .reasoning_floor_time_policy import HORIZON_MS, STEP_MS


def reference_join(archive, meta, rows, counts):
    if len(meta) != counts["included"] or len(set(meta["id"])) != len(meta):
        raise ValueError("Incomplete prediction membership")
    result = np.empty(len(meta), TRUTH)
    seen = Counter()
    n = 0
    for row in rows:
        items = words(archive, row, Counter())
        mapping = gold(archive, row, released=True)
        previous = History(items)
        for index, w in anchors(items, row, seen):
            key = meta[n]
            observations, events = previous.at(w)
            if not (
                key["id"].decode() == w.opaque
                and key["word"] == w.text
                and key["speaker"] == w.speaker
                and key["team"] == row["team"]
                and key["shared"] == row["shared"]
                and key["ticks"] == (w.span[1] - w.span[0]) // 4
                and key["overlap"] == observations.overlap
                and key["onset"] == activity(items, index)
                and key["partner"] == bool(recent_actor(w, events))
            ):
                raise ValueError("Mismatched trigger, speaker or observations")
            result[n] = answer(mapping, items, index)
            n += 1
    if n != len(meta) or dict(seen) != counts:
        raise ValueError("Reference exclusions changed")
    return result


def subset_summary(y, policies, groups, task, keep):
    return {
        key: summary(y[keep], selected(policies[key], keep), groups[keep], task)
        for key in CONCISE
    }


def readout(scores, meta, outcome, part, task, choice):
    keep = feedback(meta)
    current = meta[keep]
    groups = current["team"]
    target = outcome[task]
    y = target[keep]
    full = decisions(scores, meta["onset"], task)
    controls = subset_summary(target, full, meta["team"], task, ~keep)
    policies = {name: selected(p, keep) for name, p in full.items()}
    del full
    rows = {name: summary(y, p, groups, task) for name, p in policies.items()}
    population = {
        "triggers": len(y),
        "people": len(set(current["speaker"])),
        "groups": len(set(groups)),
        "class_counts": np.bincount(y).tolist(),
        "observed_first_onset_or_quiet": np.bincount(
            current["onset"], minlength=BINS + 1
        ).tolist(),
        "last_partner_words_available": int(current["partner"].sum()),
        "overlap": int(current["overlap"].sum()),
    }
    compare = {}
    for a, b in (
        ("exact", "direct0"),
        ("exact", "tree160"),
        ("exact", "direct160"),
        ("exact", "onset"),
        ("exact", choice),
        ("binary_exact", "direct160"),
        ("binary_exact", "direct0"),
        ("bellman", "tree160"),
        ("bellman", choice),
        ("bellman", "confidence"),
        ("bellman", "exact"),
        ("preserve_top", "tree160"),
    ):
        primary = (
            part == "scenario" and task == "role" and (a, b) == ("exact", "direct0")
        )
        compare[a + "_minus_" + b] = paired_change(
            y, policies[a], policies[b], groups, task, primary
        )
    masks = {
        "no_overlap": ~current["overlap"],
        "partner_observable": current["partner"],
    }
    if part == "scenario":
        masks["disjoint_from_natural"] = ~current["shared"]
    subsets = {
        name: subset_summary(y, policies, groups, task, mask)
        for name, mask in masks.items()
    }
    first = np.minimum(current["onset"] + 80 // STEP_MS, BINS)
    late = decisions(scores[keep], first, task)
    subsets["onset_80ms_late"] = {
        name: summary(y, late[name], groups, task) for name in CONCISE
    }
    return {
        "feedback": population,
        "policies": rows,
        "fixed_selected_on_calibration": choice,
        "paired": compare,
        "retrospective_static_mixtures": {
            k: matched(rows, k)
            for k in ("exact", "preserve_top", "bellman", "binary_exact")
        },
        "subsets": subsets | {"non_feedback_starters": controls},
        "diagnostic": diagnostics(current, outcome[keep], policies, task),
    }


def evaluate(part, task, meta, target, lock):
    result = {}
    mask = feedback(meta)
    y = target[task][mask]
    groups = meta["team"][mask]
    ablations = {}
    prev = None
    for arm in ARMS:
        scores = np.fromfile(HOME / f"{part}_{arm}.bin", dtype=FORECAST)
        if len(scores) != len(meta):
            raise ValueError("Incomplete policy forecasts")
        policies = decisions(scores[mask], meta["onset"][mask], task)
        observed = {name: policies[name] for name in CONCISE}
        del policies
        effect = {}
        if prev is not None:
            effect = {
                name: paired_change(y, observed[name], prev[name], groups, task)
                for name in ("direct0", "exact", "bellman")
            }
        if arm != "mixed":
            ablations[arm] = {
                "feedback": {
                    key: summary(y, p, groups, task) for key, p in observed.items()
                }
            }
        else:
            best = lock["calibration"]["arms"][arm]["fixed"][task]["selected"]
            result = readout(scores, meta, target, part, task, best)
        if effect:
            ablations.setdefault(arm, {})["minus_previous_features"] = effect
        prev = observed
        del scores
    return result | {"ablations": ablations}


def standard(scenario):
    evidence = scenario["paired"]
    primary = evidence["exact_minus_direct0"]
    row = dict(zip(COLUMNS, scenario["policies"]["exact"], strict=True))
    criteria = {
        "same_actions_as_full_tree": evidence["exact_minus_tree160"]["actions_changed"]
        == 0,
        "gain_over_direct_zero": primary["team_utility_per100"] > 0
        and primary["one_sided_p"] <= 0.05,
        "all_mean_under_or_equal_120": row["mean_ms"] <= 120,
        "selected_mean_under_or_equal_144": row["selected_ms"] is not None
        and row["selected_ms"] <= 0.9 * HORIZON_MS,
    }
    return {"criteria": criteria, "all_pass": all(criteria.values())}


def serialize(value):
    data = json.dumps(value, sort_keys=True, indent=2, allow_nan=False)
    return (
        re.sub(
            r"\[\s*[-.0-9nule]+(?:,\s*[-.0-9nule]+)*\s*\]",
            lambda m: json.dumps(json.loads(m[0])),
            data,
        )
        + "\n"
    )


def score():
    lock = check_lock()
    entries = split()
    result = {
        "prediction_lock_sha256": digest(LOCK),
        "policy_columns": list(COLUMNS),
        "exit_rows": ["immediate", "strictly_between", "terminal"],
        "exit_columns": [
            "eligible",
            "routed",
            "right",
            "mean_confidence",
            "accuracy",
            "ece_0.05_bins",
        ],
        "features_in_order": list(ARMS),
        "delay_grid_ms": list(range(0, HORIZON_MS + 1, STEP_MS)),
        "onsets": "bin_started_at_corresponding_grid_point_last_means_no_onset",
        "role_labels": ["passive", "wait", "recognize_assessment", "defer"],
        "continuation_labels": ["no_new_lexical_start", "new_lexical_start", "defer"],
        "population": "feedback_only_except_non_feedback_starters",
        "unlabeled_human_reference_at_freeze": True,
        "primary_panel": "scenario_role",
        "diagnostic_only": [
            "natural_continuation",
            "scenario_continuation",
            "unpriced_fixed_mixture_envelopes_on_same_cohort",
        ],
        "outcome_hashes": {},
    }
    with ZipFile(ARCHIVE) as archive:
        for part in EVALUATION:
            meta = np.fromfile(HOME / f"{part}_meta.bin", dtype=META)
            outcome = reference_join(
                archive, meta, entries[part], lock["datasets"][part]["counts"]
            )
            result["outcome_hashes"][part] = sha256(outcome.tobytes()).hexdigest()
            for task in (
                ("role", "continuation") if part == "scenario" else ("continuation",)
            ):
                name = part + "_" + task
                result[name] = evaluate(part, task, meta, outcome, lock)
                print(
                    name,
                    result[name]["feedback"],
                    result[name]["policies"]["exact"],
                    flush=True,
                )
    result["standard"] = standard(result["scenario_role"])
    content = serialize(result)
    if json.loads(content) != result:
        raise ValueError("Non-reproducible output types")
    if RESULT.exists():
        if RESULT.read_text() != content:
            raise ValueError("Refusing to replace an earlier readout")
    else:
        with RESULT.open("x") as file:
            file.write(content)
    print("released", result["standard"], digest(RESULT))
