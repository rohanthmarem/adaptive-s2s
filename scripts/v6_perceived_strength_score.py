from __future__ import annotations

from collections import Counter

import numpy as np

from scripts.v6_perceived_strength_data import ACTORS, official_names
from scripts.v6_perceived_strength_features import ARMS, CONTROLS, EPS, LEGACY


DRAWS = 10000
SEED = 510024


def _correlation(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    a = x - x.mean()
    b = y - y.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return None
    return float(np.clip((a @ b) / denominator, -1, 1))


def _ranks(x):
    _, indices, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[indices]


def _center(x):
    actors = x.reshape(-1, 60)
    return (actors - actors.mean(axis=1, keepdims=True)).ravel()


def _difference(x):
    return x[::2] - x[1::2]


def agreement(score, human):
    delta = _difference(score)
    model = np.where(abs(delta) <= EPS, 0, np.sign(delta))
    votes = np.sign(_difference(human))[:, None]
    return (1 + model * votes) / 2


def resampling(actor_count):
    return np.random.Generator(np.random.PCG64(SEED)).integers(
        actor_count, size=(DRAWS, actor_count)
    )


def intervals(credits):
    means = credits.reshape(-1, 30, len(ARMS)).mean(axis=1)
    draws = resampling(len(means))
    estimates = np.empty((DRAWS, len(ARMS)), np.float64)
    for i in range(0, DRAWS, 250):
        estimates[i:i + 250] = means[draws[i:i + 250]].mean(axis=1)
    return tuple(
        np.quantile(rows, [0.025, 0.975], axis=0, method="linear").T
        for rows in (estimates, estimates[:, :1] - estimates)
    )


def _groups(actors):
    labels = np.array([list(map(int, name[:-4].split("-"))) for name in official_names(actors)[::2]])
    return {
        name: {str(i): labels[:, column] == i for i in np.unique(labels[:, column])}
        for name, column in (("line", 4), ("emotion", 2), ("requested", 3))
    }


def _human_report(panel):
    odd = _difference(panel[:, ::2].sum(1))
    even = _difference(panel[:, 1::2].sum(1))
    total = odd + even
    return {
        "clips": len(panel),
        "pairs": len(total),
        "speakers": len(total) // 30,
        "ratings": panel.size,
        "histogram": {str(key): int(value) for key, value in sorted(Counter(panel.ravel()).items())},
        "preferred_take_1": int((total > 0).sum()),
        "preferred_take_2": int((total < 0).sum()),
        "equal_means": int((total == 0).sum()),
        "mean_first_minus_second": float(total.mean() / 10),
        "mean_absolute_difference": float(abs(total).mean() / 10),
        "odd_even_concordance": float(((1 + np.sign(odd) * np.sign(even)) / 2).mean()),
        "odd_even_either_tied": int(((odd == 0) | (even == 0)).sum()),
    }


def _report(score, panel, actors):
    human = panel.mean(axis=1)
    credits = agreement(score, human)
    ci, paired = intervals(credits)
    masks = _groups(actors)
    arms = {}
    for i, name in enumerate(ARMS):
        x, credit = score[:, i], credits[:, i]
        model_ties = abs(_difference(x)) <= EPS
        human_ties = _difference(human) == 0
        arms[name] = {
            "concordance": float(credit.mean()),
            "ci95": ci[i].tolist(),
            "ordered_minus_arm": float((credits[:, 0] - credit).mean()),
            "paired_ci95": paired[i].tolist(),
            "wins": int((credit == 1).sum()),
            "losses": int((credit == 0).sum()),
            "human_ties": int(human_ties.sum()),
            "model_ties": int(model_ties.sum()),
            "both_tied": int((model_ties & human_ties).sum()),
            "delta_pearson": _correlation(_difference(x), _difference(human)),
            "pooled_pearson": _correlation(x, human),
            "pooled_spearman": _correlation(_ranks(x), _ranks(human)),
            "actor_centered_pearson": _correlation(_center(x), _center(human)),
            "breakdown": {
                key: {
                    level: {"pairs": int(mask.sum()), "concordance": float(credit[mask].mean())}
                    for level, mask in groups.items()
                }
                for key, groups in masks.items()
            },
        }
    return {"support": _human_report(panel), "arms": arms}


def evidence(arms):
    passed = all(arms[name]["paired_ci95"][0] > 0 for name in CONTROLS)
    return {
        "ordered_evidence": passed,
        "perceptual_advantage": passed and arms["acted"]["paired_ci95"][0] > 0,
    }


def assess(score, panel):
    if (
        score.shape != (1440, len(ARMS)) or score.dtype != np.float64
        or not np.isfinite(score).all() or panel.shape != (1440, 10)
        or panel.dtype.kind not in "iu" or (panel < 1).any() or (panel > 5).any()
    ):
        raise ValueError("Incomplete or invalid transfer predictions or responses")
    panel = panel.astype(np.int64, copy=False)
    full = _report(score, panel, ACTORS)
    indices = np.arange(1440).reshape(24, 60)[np.array(LEGACY) - 1].ravel()
    return {
        "all": full,
        "legacy": _report(score[indices], panel[indices], LEGACY),
        "decision": evidence(full["arms"]),
    }
