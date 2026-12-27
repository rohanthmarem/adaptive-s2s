from __future__ import annotations

import hashlib
import math

import numpy as np

from scripts.v6_turn_warning_data import CFG, require
from scripts.v6_turn_warning_model import weight

EVAL = CFG["evaluation"]
ACTION = EVAL["action"]
PRICE = ACTION["cost_false_positive"]
LIMIT = ACTION["threshold"]
FOCUS = ("base", "past", "lag", "joint")
UTILITIES = ("brier_reduction", "log_loss_reduction", "net_value_gain_per100")
REDUCE = "brier_reduction"


def discrimination(y, p):
    order = np.argsort(-p, kind="stable")
    ranked = y[order]
    positive = int(y.sum())
    negative = len(y) - positive
    if not positive or not negative:
        return {"average_precision": None, "auroc": None}
    last = np.r_[np.flatnonzero(np.diff(p[order]) != 0), len(p) - 1]
    tp = np.r_[0, np.cumsum(ranked)[last]]
    fp = np.r_[0, last + 1] - tp
    ap = np.sum(np.diff(tp) * tp[1:] / (last + 1)) / positive
    auc = np.sum(np.diff(fp) * (tp[:-1] + tp[1:]) * 0.5) / (positive * negative)
    return {"average_precision": float(ap), "auroc": float(auc)}


def cluster_draws(points, n_draws):
    n = len(points)
    rng = np.random.default_rng(EVAL["seed"])
    means = []
    for start in range(0, n_draws, 256):
        batch = min(n_draws - start, 256)
        idx = rng.integers(n, size=(batch, n), dtype=np.int32)
        idx += n * np.arange(batch, dtype=np.int32)[:, None]
        counts = np.bincount(idx.ravel(), minlength=batch * n).reshape(batch, n)
        means.append(
            np.einsum("bc,cjk->bjk", counts.astype(float) / n, points, optimize=False)
        )
    return np.concatenate(means)


def estimate(values, samples):
    return {
        "estimate": float(values.mean()),
        "paired95": np.quantile(samples, [0.025, 0.975]).tolist()
        if len(values) > 1
        else None,
    }


def gains(points, names, draws):
    boot = cluster_draws(points, draws)
    result = {}
    aligned = names.index("joint")
    for other, name in enumerate(names):
        if other == aligned:
            continue
        paired = {}
        for i, metric in enumerate(UTILITIES):
            values = points[:, aligned, i] - points[:, other, i]
            sampled = boot[:, aligned, i] - boot[:, other, i]
            paired[metric] = estimate(values, sampled)
            if i == 0:
                paired[metric].update(
                    wins=int((values > 0).sum()),
                    ties=int((values == 0).sum()),
                    losses=int((values < 0).sum()),
                )
        result["joint_over_" + name] = paired
    result["joint_over_silence"] = {
        UTILITIES[-1]: estimate(points[:, aligned, 2], boot[:, aligned, 2])
    }
    return result


def score(data, rows, mask, names, draws):
    y = data.target[mask]
    ids = data.call[mask]
    if not len(y):
        return {"scored": 0, "calls": 0}
    require(np.isin(y, [0, 1]).all(), "Unobserved customer used as label")
    p = np.column_stack([rows[k][mask] for k in names])
    require(np.isfinite(p).all(), "Unscored row in evaluation")
    warnings = p >= LIMIT
    tp = warnings & (y[:, None] == 1)
    fp = warnings & (y[:, None] == 0)
    brier = (p - y[:, None]) ** 2
    loss = -np.where(y[:, None] == 1, np.log(p), np.log1p(-p))
    utility = 100 * (tp - PRICE * fp)
    calls = np.unique(ids)
    points = []
    auc = []
    for call in calls:
        group = ids == call
        points.append(
            np.column_stack(
                (
                    -brier[group].mean(axis=0),
                    -loss[group].mean(axis=0),
                    utility[group].mean(axis=0),
                )
            )
        )
        yes = p[group & (y == 1)]
        no = p[group & (y == 0)]
        if len(yes) and len(no):
            auc.append(
                (0.5 + 0.5 * np.sign(yes[:, None, :] - no[None, :, :])).mean(
                    axis=(0, 1)
                )
            )
    points = np.asarray(points)
    means = points.mean(axis=0)
    concordance = np.mean(auc, axis=0) if auc else None
    arms = {}
    for i, k in enumerate(names):
        alerted = int(warnings[:, i].sum())
        hits = int(tp[:, i].sum())
        misses = int(y.sum() - hits)
        false = int(fp[:, i].sum())
        arms[k] = {
            "call_brier": float(-means[i, 0]),
            "call_log_loss": float(-means[i, 1]),
            "call_net_value_per100": float(means[i, 2]),
            "within_call_auroc": float(concordance[i]) if auc else None,
            "pooled": {
                **discrimination(y, p[:, i]),
                "mean_risk": float(p[:, i].mean()),
                "alerts": alerted,
                "tp": hits,
                "fp": false,
                "fn": misses,
                "tn": len(y) - hits - false - misses,
                "precision": hits / alerted if alerted else None,
                "recall": hits / (hits + misses) if hits + misses else None,
            },
        }
    checks = {}
    for key in ("past", "joint"):
        prediction = rows[key][mask]
        manual = math.fsum(
            math.fsum(
                (float(a) - float(b)) ** 2
                for a, b in zip(y[ids == c], prediction[ids == c], strict=True)
            )
            / int((ids == c).sum())
            for c in calls
        ) / len(calls)
        require(
            abs(arms[key]["call_brier"] - manual) < 1e-12,
            "Independent Brier recount failed",
        )
        checks[key] = manual
    compared = gains(points, list(names), draws)
    require(
        abs(
            checks["past"]
            - checks["joint"]
            - compared["joint_over_past"][REDUCE]["estimate"]
        )
        < 1e-12,
        "Brier direction mismatch",
    )
    return {
        "scored": len(y),
        "positives": int(y.sum()),
        "calls": len(calls),
        "calls_with_both": len(auc),
        "arms": arms,
        "gains": compared,
    }


def censoring(data, rows, offered):
    y = data.target[offered]
    w = weight(data.call[offered])
    known = y >= 0
    flags = {k: (rows[k][offered] >= LIMIT).astype(int) for k in FOCUS}
    switches = flags["joint"] - flags["past"]
    value = switches * np.where(y == 1, 1, -PRICE)
    pessimistic = np.where(known, value, np.minimum(switches, -PRICE * switches))
    optimistic = np.where(known, value, np.maximum(switches, -PRICE * switches))
    return {
        "opportunities": len(y),
        "scored": int(known.sum()),
        "excluded": {
            reason: int((y == -(i + 1)).sum())
            for i, reason in enumerate(CFG["question"]["censor"])
        },
        "all_alerts": {k: int(v.sum()) for k, v in flags.items()},
        "unobserved_alerts": {k: int(v[~known].sum()) for k, v in flags.items()},
        "joint_over_past_all_opportunities_call_value_bounds_per100": [
            100 * float(np.sum(w * v)) for v in (pessimistic, optimistic)
        ],
        "gained_alerts_on_known_positive": int(((switches == 1) & (y == 1)).sum()),
        "lost_alerts_on_known_positive": int(((switches == -1) & (y == 1)).sum()),
        "gained_alerts_on_known_negative": int(((switches == 1) & (y == 0)).sum()),
        "lost_alerts_on_known_negative": int(((switches == -1) & (y == 0)).sum()),
    }


def time_sensitivity(data, rows, scored):
    def subset(mask):
        target = data.target[mask]
        w = weight(data.call[mask])
        gain = (rows["past"][mask] - target) ** 2 - (rows["joint"][mask] - target) ** 2
        return {
            "calls": len(set(data.call[mask])),
            "scored": len(target),
            "positives": int(target.sum()),
            "brier_reduction": float(np.sum(w * gain)),
        }

    return [
        {
            "held_day": subset(scored & (data.day == d)),
            "other_days": subset(scored & (data.day != d)),
        }
        for d in np.unique(data.day[scored])
    ]


def evaluate(data, rows, draws=EVAL["draws"]):
    offered = np.isfinite(rows["joint"])
    eligible = offered & (data.target >= 0)
    require(
        all(np.array_equal(np.isfinite(v), offered) for v in rows.values()),
        "Arm-specific exclusions",
    )
    panels = {
        "all": eligible,
        "new_onset": eligible & (data.current == 0),
        "persistence": eligible & (data.current == 1),
        "unknown_current": eligible & (data.current < 0),
        "current_complete": eligible & data.recognized,
        "current_no_match": eligible & ~data.recognized,
        "first_spoken": eligible & data.first,
    }
    report = {
        key: score(data, rows, mask, list(rows) if key == "all" else FOCUS, draws)
        for key, mask in panels.items()
    }
    return {
        "forecast_fingerprint": {
            name: hashlib.sha256(
                value[offered].round(12).astype("<f8").tobytes()
            ).hexdigest()
            for name, value in rows.items()
        },
        "censoring": censoring(data, rows, offered),
        "panels": report,
        "date_checks": time_sensitivity(data, rows, eligible),
    }


def decision(expanding, transport):
    detail = expanding["panels"]
    totals = detail["all"]["gains"]
    primary = totals["joint_over_past"][REDUCE]
    checks = [
        primary["paired95"][0] > 0,
        totals["joint_over_base"][REDUCE]["estimate"] > 0,
        totals["joint_over_lag"][REDUCE]["estimate"] > 0,
        detail["new_onset"]["gains"]["joint_over_past"][REDUCE]["estimate"] > 0,
        transport["panels"]["all"]["gains"]["joint_over_past"][REDUCE]["estimate"] > 0,
        totals["joint_over_past"][UTILITIES[-1]]["estimate"] > 0,
        totals["joint_over_silence"][UTILITIES[-1]]["estimate"] > 0,
    ]
    return {
        "primary": primary,
        "criteria": dict(zip(EVAL["evidence_bar"], checks, strict=True)),
        "all_passed": all(checks),
        "live": False,
    }
