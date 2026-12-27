from itertools import product

import numpy as np

from policy_iud.ridge import events


def measurements(table, score, valid, exchange=None):
    a, b = table.positive, table.negative
    if exchange is not None:
        a, b = np.where(exchange, b, a), np.where(exchange, a, b)
    return events(score[a], score[b], valid[a], valid[b])


def totals(x, take=None):
    return {
        name: (float(values[take].sum()) if name == "order" else int(values[take].sum()))
        for name, values in x.items()
    }


def leave_out(values, group):
    estimates = [values[group != i].mean() for i in np.unique(group)]
    return [float(min(estimates)), float(max(estimates))]


def sign_flip(values, group):
    groups = np.unique(group)
    if len(groups) > 14:
        raise ValueError("Exact test only defined for the primary groups")
    aggregated = np.asarray([values[group == i].sum() for i in groups])
    signs = np.asarray(list(product((-1, 1), repeat=len(groups))))
    return float((np.abs(signs @ aggregated) >= abs(values.sum()) - 1e-12).mean())


def counts(group, rng, draws):
    names, ids = np.unique(group, return_inverse=True)
    n = len(names)
    return rng.multinomial(n, np.full(n, 1. / n), size=draws)[:, ids]


def bootstrap(table, seed, draws=10000):
    rng = np.random.default_rng(seed)
    weights = counts(table.speaker, rng, draws) * counts(table.family, rng, draws)
    if (weights.sum(1) == 0).any():
        raise ValueError("Missing speaker by family cell")
    return weights / weights.sum(1, keepdims=True)


def interval(values, weights):
    return np.quantile(weights @ values, [.025, .975]).tolist()


def summarize(table, weights, left, right):
    summary = {}
    for key in ("both", "order"):
        values = left[key] - right[key]
        summary[key] = {
            "mean": float(values.mean()), "ci95": interval(values, weights),
            "wins": int((values > 0).sum()), "losses": int((values < 0).sum()),
            "sign_flip_p_speaker": sign_flip(values, table.speaker),
            "sign_flip_p_family": sign_flip(values, table.family),
            "omit_speaker": leave_out(values, table.speaker),
            "omit_family": leave_out(values, table.family),
        }
    return summary


def inference(table, weights, left, right):
    differences = summarize(table, weights, left, right)
    bounds = {key: interval(left[key], weights) for key in ("both", "order")}
    success = all(
        differences[key]["ci95"][0] > 0 and bounds[key][0] > chance
        for key, chance in (("both", .25), ("order", .5))
    )
    return {"difference": differences, "contender_ci95": bounds, "joint_gate": success}
