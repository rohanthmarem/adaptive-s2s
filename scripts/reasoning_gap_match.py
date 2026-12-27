from functools import cache
from itertools import product

import numpy as np
from reasoning_gap_data import ACTIONS, PLAN, require

BASELINE = ACTIONS.index(PLAN["training"]["reference_frames"])
COSTS = ("harm_per_hour", "delay_ms")


def dev_points(curves):
    reference = curves["fixed"][BASELINE]
    choices = {}
    for arm, pairs in curves.items():
        if arm == "fixed":
            continue
        choices[arm] = {}
        for k, target in enumerate(COSTS):
            options = [
                (cost[k], cost[1 - k], i)
                for i, cost in enumerate(pairs)
                if cost[1 - k] <= reference[1 - k]
            ]
            options.append((reference[k], reference[1 - k], len(pairs)))
            index = min(options)[-1]
            choices[arm][target] = (
                ["fixed", BASELINE] if index == len(pairs) else [arm, index]
            )
    return choices


def bound(points, cap):
    x, y = points.T
    early = np.flatnonzero(x <= cap + 1e-10)
    if not len(early):
        return None
    late = np.flatnonzero(x > cap + 1e-10)
    best = int(early[np.argmin(y[early])])
    result = (float(y[best]), best, best, 0.0)
    if len(late):
        a, b = early[:, None], late[None, :]
        fraction = np.maximum(0, cap - x[a]) / (x[b] - x[a])
        value = (1 - fraction) * y[a] + fraction * y[b]
        i, j = np.unravel_index(value.argmin(), value.shape)
        if value[i, j] < result[0]:
            result = (
                float(value[i, j]),
                int(early[i]),
                int(late[j]),
                float(fraction[i, j]),
            )
    return result


@cache
def team_samples(n):
    require(n == 5, "Expected five independent teams")
    rows = np.array(
        [np.bincount(draw, minlength=n) for draw in product(range(n), repeat=n)]
    )
    weights, counts = np.unique(rows, axis=0, return_counts=True)
    return weights / n, counts


def matched(candidate, reference, target):
    k = COSTS.index(target)
    n = len(candidate)
    require(candidate.shape == (n, 2) and reference.shape[0] == n, "Unmatched teams")

    def compare(w):
        point = w @ candidate
        curve = np.einsum("i,ijk->jk", w, reference)
        best = bound(curve[:, [1 - k, k]], point[1 - k])
        if best is None:
            return None, None
        return float(best[0] - point[k]), best

    improvement, control = compare(np.ones(n) / n)
    weights, draws = team_samples(n)
    improvements = [compare(w)[0] for w in weights]
    values = np.repeat([np.nan if v is None else v for v in improvements], draws)
    finite = values[np.isfinite(values)]
    return {
        "gain": improvement,
        "control_cost_lo_hi_mix_hi": control,
        "infeasible": int(len(values) - len(finite)),
        "paired95_feasible": np.quantile(finite, [0.025, 0.975]).tolist()
        if len(finite)
        else None,
        "leave_one_team_out": [compare(w)[0] for w in (1 - np.eye(n)) / (n - 1)],
    }
