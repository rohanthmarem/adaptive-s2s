from __future__ import annotations

from collections import Counter
from itertools import product

import numpy as np
from reasoning_uptake_model import confidence


def macro(teams, values):
    return float(np.mean([values[teams == team].mean() for team in np.unique(teams)]))


def change(teams, delta):
    if not len(teams):
        return None
    groups = np.unique(teams)
    avg = np.array([delta[teams == g].mean() for g in groups])
    draws = np.random.default_rng(8890).choice(avg, size=(10000, len(avg)))
    interval = np.percentile(draws.mean(1), [2.5, 97.5]).tolist()
    signs = np.asarray(list(product((-1, 1), repeat=len(avg))))
    return {
        "teams": len(avg),
        "team_mean": float(avg.mean()),
        "ci95": interval,
        "sign_p_one_sided": float(np.mean(signs @ avg >= avg.sum() - 1e-12)),
        "positive_teams": int((avg > 0).sum()),
        "by_team": dict(zip(groups.tolist(), avg.tolist(), strict=True)),
    }


def losses(probabilities, route):
    stacks = probabilities[None] if probabilities.ndim == 2 else probabilities
    active = route >= 0
    values = np.maximum(route, 0)
    gate, conditional = stacks[:, :, 0], stacks[:, :, 1]
    tri = (
        (1 - gate - (~active)) ** 2
        + (gate * (1 - conditional) - (route == 0)) ** 2
        + (gate * conditional - (route == 1)) ** 2
    )
    log = -np.log(np.clip(np.where(values, conditional, 1 - conditional), 1e-12, 1.0))
    return {
        "route_brier": ((conditional - values) ** 2).mean(0),
        "route_log": log.mean(0),
        "route_correct": ((conditional >= 0.5) == values).mean(0),
        "gate_brier": ((gate - active) ** 2).mean(0),
        "joint_brier": tri.mean(0),
    }


def staging(pred, route, threshold):
    p = pred[None] if pred.ndim == 2 else pred
    chose = confidence(p) >= threshold
    match = ((p[:, :, 1] >= 0.5) == route) & (route >= 0)
    return {
        "correct": float(np.sum(chose & match, axis=1).mean()),
        "wrong": float(np.sum(chose & ~match, axis=1).mean()),
        "defer": float(np.sum(~chose, axis=1).mean()),
    }


def conditional(scores, route, teams, mask):
    selection = mask & (route >= 0)
    if not selection.any():
        return {"n": 0}
    subset = teams[selection]
    summary = {}
    for name, values in scores.items():
        summary[name] = {
            k: macro(subset, v[selection])
            for k, v in values.items()
            if k.startswith("route_")
        }
    delta = scores["semantic"]["route_brier"] - scores["current"]["route_brier"]
    return {
        "n": int(selection.sum()),
        "assess": int(np.sum(route[selection] == 1)),
        "arms": summary,
        "primary_gain": change(subset, delta[selection]),
    }


def summarize(predictions, replies, keys, eligible, meta):
    teams = keys["team"][eligible]
    splits = keys["split"][eligible]
    novel = keys["unseen"][eligible]
    kept = [r for r, take in zip(replies, eligible, strict=True) if take]
    if not kept:
        raise ValueError("No new eligible questions")
    route = np.array([r.route for r in kept])
    delay = np.array([r.delay for r in kept])
    ready = route >= 0
    ids = [r.target_id for r in kept if r.route >= 0]
    if len(ids) != len(set(ids)):
        raise ValueError("Double-counted human response")
    support = {
        k: {
            name: int(np.sum((teams == k) & (route == code)))
            for name, code in (("assess", 1), ("inform", 0), ("other", -1))
        }
        for k in np.unique(teams).tolist()
    }
    enough = (
        min(int((route == i).sum()) for i in (0, 1)) >= 25
        and sum(c["assess"] > 0 and c["inform"] > 0 for c in support.values()) >= 6
    )
    metrics = {}
    scores = {}
    for arm, raw in predictions.items():
        p = raw[..., eligible, :]
        values = losses(p, route)
        scores[arm] = values
        metrics[arm] = {
            "gate_brier": macro(teams, values["gate_brier"]),
            "joint_brier": macro(teams, values["joint_brier"]),
            "staged_counts": staging(p, route, meta["thresholds"][arm]),
        }
    gains = {
        ref: change(
            teams[ready],
            (vals["route_brier"] - scores["current"]["route_brier"])[ready],
        )
        for ref, vals in scores.items()
        if ref != "current"
    }
    full = change(
        teams, scores["semantic"]["joint_brier"] - scores["current"]["joint_brier"]
    )
    comparison = change(
        teams[ready],
        (scores["direct"]["route_brier"] - scores["semantic"]["route_brier"])[ready],
    )
    conditions = {
        "both_classes_and_six_teams": bool(enough),
        "primary": bool(
            gains["semantic"]
            and gains["semantic"]["team_mean"] > 0
            and gains["semantic"]["sign_p_one_sided"] <= 0.05
        ),
        "all_controls": all(
            gains[k] and gains[k]["team_mean"] > 0 for k in ("cheap", "lag", "shuffle")
        ),
        "joint": full["team_mean"] > 0,
    }
    panels = {
        "all": np.ones(len(kept), bool),
        "delay_ge_200ms": delay >= 200_000,
        "unseen_question": novel,
        "validation": splits == "validation",
        "test": splits == "test",
    }
    return {
        "offered_after_input_screen": len(replies),
        "excluded_prior_count": int((~eligible).sum()),
        "new_questions": len(kept),
        "immediate_events": dict(Counter(r.outcome for r in kept)),
        "linked_events": dict(Counter(r.outcome for r in kept if r.linked)),
        "per_team_support": support,
        "unique_primary_replies": len(ids),
        "all_question_metrics": metrics,
        "joint_gain_over_semantic": full,
        "conditional": {
            name: conditional(scores, route, teams, mask)
            for name, mask in panels.items()
        },
        "conditional_gain_current_vs": gains,
        "conditional_gain_semantic_vs_direct": comparison,
        "upgrade_checks": conditions,
        "passes": all(conditions.values()),
    }
