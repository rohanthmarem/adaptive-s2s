from collections import defaultdict

import numpy as np
from scipy.special import log_softmax

from scripts import v6_listener_shift as study
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

SPEC = study.SPEC
RULE = SPEC["score"]
FOCUS = ("listener_ce", "majority_accuracy", "majority_uar", "pair_both", "pair_reversed")
CODES = SPEC["controls"]


def outcomes(grid):
    from scripts import v6_mcae_score as zh
    from scripts import v6_subesco_score as bn

    result = {}
    for d, module, receipt in [("subesco", bn, bn.AUDIT), ("mcae", zh, zh.data.AUDIT)]:
        keys, p, pairs, check = module.population()
        who = np.unique([x.actor for x in keys], return_inverse=True)[1]
        if (
            committed(receipt) != check
            or len(pairs) != SPEC["corpora"][d]["pairs"]
            or not np.array_equal(who, grid[d][0])
            or not np.array_equal(p.argmax(axis=1)[pairs[:, :2]], pairs[:, 2:])
        ):
            raise ValueError("Target ballots or speaker alignment changed")
        result[d] = p, pairs, digest(receipt)
    return result


def panel(actors, votes, pairs):
    if (
        votes.shape != (len(actors), 7)
        or not np.isfinite(votes).all()
        or (votes < 0).any()
        or not np.allclose(votes.sum(1), 1, atol=1e-12, rtol=0)
        or pairs.ndim != 2
        or pairs.shape[1] != 4
        or pairs.dtype.kind not in "iu"
        or not len(pairs)
        or pairs.min() < 0
        or np.any(pairs[:, :2] >= len(votes))
        or not np.array_equal(votes.argmax(1)[pairs[:, :2]], pairs[:, 2:])
        or np.any(pairs[:, 2] == pairs[:, 3])
        or np.any(actors[pairs[:, 0]] != actors[pairs[:, 1]])
        or (votes.max(1)[pairs[:, :2]] <= 0.5).any()
    ):
        raise ValueError("Expected matched listener majorities")
    groups = []
    for k in np.unique(actors):
        index = np.flatnonzero(actors == k)
        rows = pairs[actors[pairs[:, 0]] == k].copy()
        if not len(rows):
            raise ValueError("Missing speaker contrast")
        rows[:, :2] = np.searchsorted(index, rows[:, :2])
        groups.append((k, index, votes[index], rows))
    return groups


def measures(x, votes, pairs, delta):
    majority = votes.max(1) > 0.5
    y = votes.argmax(1)
    classes = np.unique(y[majority])
    i, j, a, b = pairs.T
    anchor = (x[i, a] - x[i, b]) + (x[j, b] - x[j, a])
    adjusted = x[None] + delta[:, None, :]
    raw = (adjusted[:, i, a] - adjusted[:, i, b]) + (adjusted[:, j, b] - adjusted[:, j, a])
    if not np.allclose(raw, anchor[None], atol=1e-10, rtol=0):
        raise ValueError("An offset changed a within-speaker margin")
    lp = log_softmax(adjusted, axis=2)
    labels = adjusted.argmax(2)
    ok = labels == y
    hits = (labels[:, i] == a) & (labels[:, j] == b)
    inverse = (labels[:, i] == b) & (labels[:, j] == a)
    return {
        "listener_ce": -np.einsum("cnk,nk->c", lp, votes) / len(x),
        "majority_accuracy": ok[:, majority].mean(1),
        "majority_uar": np.mean([ok[:, majority & (y == k)].mean(1) for k in classes], axis=0),
        "pair_both": hits.mean(1),
        "pair_reversed": inverse.mean(1),
        "pair_direction": np.full(len(delta), (anchor > 0).mean()),
        "entropy": -np.einsum("cnk,cnk->c", lp, np.exp(lp)) / len(x),
        **{"share_" + str(k): (labels == k).mean(1) for k in range(7)},
    }


def blocks(x, partition, offsets):
    by_speaker = []
    for k, index, votes, pairs in partition:
        changes = np.concatenate([offsets[c][k] for c in CODES])
        stats = measures(x[index], votes, pairs, changes)
        by_speaker.append(stats)
    return {
        m: np.stack([row[m] for row in by_speaker]).reshape(len(partition), len(CODES), -1)
        for m in by_speaker[0]
    }


def summary(matrix):
    return {
        k: {key: float(item[:, j, :].mean()) for key, item in matrix.items()}
        for j, k in enumerate(CODES)
    }


def average(items):
    if len(items) != len(SPEC["seeds"]) or not all(row.keys() == items[0].keys() for row in items):
        raise ValueError("Expected every seed and metric")
    means = {name: np.mean([a[name] for a in items], axis=0) for name in items[0]}
    if np.ptp(means["pair_direction"], axis=1).max() > 1e-13 or not np.allclose(
        sum(means["share_" + str(i)] for i in range(7)), 1
    ):
        raise ValueError("Changed vote order or invalid posterior count")
    return means


def diff(x, y):
    if x.shape != y.shape or x.ndim != 2 or not np.isfinite(x - y).all():
        raise ValueError("Nonpaired contrast")
    return x - y


def estimate(delta, weights):
    per_actor = delta.mean(axis=1)
    by_draw = delta.mean(axis=0)
    boot = weights @ per_actor
    return (
        {
            "delta": float(per_actor.mean()),
            "interval": np.quantile(boot, [0.025, 0.975]).tolist(),
            "lower": int((per_actor < 0).sum()),
            "higher": int((per_actor > 0).sum()),
            "pools": np.quantile(by_draw, [0.05, 0.5, 0.95]).tolist(),
        },
        boot,
        by_draw,
    )


def contrast(groups, arm, setting, other, baseline, weights):
    by_domain = {}
    combined = defaultdict(list)
    for d, table in groups.items():
        results = {}
        for metric in FOCUS:
            x = table[arm][metric][:, CODES.index(setting)]
            y = table[other][metric][:, CODES.index(baseline)]
            one, boot, pools = estimate(diff(x, y), weights[d])
            results[metric] = one
            combined[metric].append((one["delta"], boot, pools))
        by_domain[d] = results
    joint = {}
    for metric, values in combined.items():
        estimates, rep, draws = zip(*values, strict=True)
        joint[metric] = {
            "delta": float(np.mean(estimates)),
            "interval": np.quantile(np.mean(rep, axis=0), [0.025, 0.975]).tolist(),
            "pools": np.quantile(np.mean(draws, axis=0), [0.05, 0.5, 0.95]).tolist(),
        }
    return {"equal_corpus": joint, "domains": by_domain}


def criteria(effects):
    if set(effects["domains"]) != set(SPEC["corpora"]):
        raise ValueError("Missing calibration domain")
    settings = RULE["gate"]
    ce = effects["equal_corpus"]["listener_ce"]
    checks = {
        "mean_ce": ce["delta"] <= settings["mean_ce_max"],
        "uncertainty": ce["interval"][1] < settings["ci_high_lt"],
    }
    for d, table in effects["domains"].items():
        checks[d + "_ce"] = table["listener_ce"]["delta"] < 0
        checks[d + "_accuracy"] = (
            table["majority_accuracy"]["delta"] >= settings["per_domain_majority_accuracy_floor"]
        )
        checks[d + "_pair"] = table["pair_both"]["delta"] >= settings["per_domain_pair_floor"]
    return {"checks": checks, "pass": all(checks.values()), "promotion": False}


def score():
    grid, banks = study.verified()
    labels = outcomes(grid)
    parts = {d: panel(grid[d][0], p, pairs) for d, (p, pairs, _) in labels.items()}
    observed = {d: defaultdict(list) for d in grid}
    seed_stats = {}
    for d, arm, model, x, offsets in banks:
        stats = blocks(x, parts[d], offsets)
        observed[d][arm].append(stats)
        seed_stats[d + "/" + model] = summary(stats)
    grouped = {
        d: {arm: average(samples) for arm, samples in table.items()}
        for d, table in observed.items()
    }
    rng = np.random.default_rng(RULE["rng"])
    weights = {}
    coverage = {}
    for d, group in parts.items():
        n = len(group)
        weights[d] = rng.multinomial(n, np.full(n, 1 / n), size=10000) / n
        count = np.asarray([len(np.unique(p[p.max(1) > 0.5].argmax(1))) for _, _, p, _ in group])
        coverage[d] = {
            "people": n,
            "min_represented_classes": int(count.min()),
            "all_classes": int((count == 7).sum()),
            "strict_majorities": int((labels[d][0].max(1) > 0.5).sum()),
            "pairs": len(labels[d][1]),
            "audit": labels[d][2],
        }
    effects = {
        arm: {k: contrast(grouped, arm, k, arm, "none", weights) for k in CODES if k != "none"}
        for arm in SPEC["arms"]
    }
    target = SPEC["primary"]
    against = {
        arm: {k: contrast(grouped, target, "n64", arm, k, weights) for k in ("none", "n64")}
        for arm in SPEC["arms"]
        if arm != target
    }
    primary = effects[target]["n64"]
    report = {
        "scope": SPEC["scope"],
        "predictions": digest(study.LOCK),
        "analysis": digest(study.PLAN),
        "population": coverage,
        "models": {d: {k: summary(v) for k, v in table.items()} for d, table in grouped.items()},
        "draws": SPEC["transform"]["draws"],
        "seeds": seed_stats,
        "effects": effects,
        "primary_against": against,
        "primary": primary,
        "decision": criteria(primary),
    }
    write_once(study.RESULT, report)
    print(report["decision"], primary["equal_corpus"])


if __name__ == "__main__":
    score()
