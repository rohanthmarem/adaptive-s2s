from __future__ import annotations

from collections import defaultdict
from itertools import combinations, product

import numpy as np

from .reasoning_floor_time_controls import FIXED, group_mean, values
from .reasoning_floor_time_policy import HORIZON_MS, PRICE, ROUTABLE, STEP_MS, Decisions

REPORT = (
    "direct0",
    "direct20",
    "direct80",
    "direct160",
    "tree160",
    "onset",
    "exact",
    "preserve_top",
    "binary_exact",
    "confidence",
    "bellman",
)
CONCISE = (
    "direct0",
    "direct80",
    "direct160",
    "tree160",
    "exact",
    "binary_exact",
    "bellman",
)
COLUMNS = (
    "right",
    "wrong",
    "deferred",
    "precision",
    "utility_per100",
    "team_utility_per100",
    "team_net_per100",
    "top_correct",
    "mean_ms",
    "selected_ms",
    "deferred_ms",
    "immediate",
    "immediate_selected",
    "delayed_to_160",
    "rounded_up_80ms_grid_mean",
    "p95_ms",
)


def number(x):
    return round(float(x), 6)


def mean(x):
    return number(np.mean(x)) if len(x) else None


def summary(truth, result, groups, task):
    reward = values(truth, result, task)
    good = reward == 1
    bad = reward < 0
    active = good | bad
    ms = result.delay
    return [
        int(good.sum()),
        int(bad.sum()),
        int((~active).sum()),
        mean(good[active]),
        number(100 * reward.mean()),
        number(group_mean(groups, 100 * reward)),
        number(100 * group_mean(groups, reward - PRICE * ms / HORIZON_MS)),
        int((result.top == truth).sum()) if np.all(result.top >= 0) else None,
        mean(ms),
        mean(ms[active]),
        mean(ms[~active]),
        int((ms == 0).sum()),
        int(np.count_nonzero((ms == 0) & active)),
        int((ms == HORIZON_MS).sum()),
        mean(((ms + 79) // 80) * 80),
        number(np.percentile(ms, 95)),
    ]


def selected(result, mask):
    return Decisions(
        result.action[mask],
        result.delay[mask],
        result.top[mask],
        result.confidence[mask],
    )


def paired_change(y, a, b, groups, task, primary=False):
    first = values(y, a, task)
    second = values(y, b, task)
    diff = first - second
    net = diff - PRICE * (a.delay.astype(float) - b.delay) / HORIZON_MS
    deltas = {
        str(key): 100 * float(diff[groups == key].mean()) for key in np.unique(groups)
    }
    d = np.array(list(deltas.values()))
    table = {
        "actions_changed": int((a.action != b.action).sum()),
        "right_created": int(((first == 1) & (second != 1)).sum()),
        "right_lost": int(((first != 1) & (second == 1)).sum()),
        "errors_created": int(((first < 0) & (second >= 0)).sum()),
        "errors_fixed": int(((first >= 0) & (second < 0)).sum()),
        "errors_shared": int(((first < 0) & (second < 0)).sum()),
        "utility_per100": number(100 * diff.mean()),
        "team_utility_per100": number(d.mean()),
        "team_net_per100": number(100 * group_mean(groups, net)),
        "teams_better_equal_worse": [
            int((d > 0).sum()),
            int((d == 0).sum()),
            int((d < 0).sum()),
        ],
        "mean_ms_change": number(a.delay.mean() - b.delay.mean()),
    }
    if primary:
        signs = np.array(list(product((-1, 1), repeat=len(d))))
        loo = (d.sum() - d) / (len(d) - 1)
        table.update(
            teams_per100={key: number(delta) for key, delta in deltas.items()},
            leave_one_out=[number(loo.min()), number(loo.max())],
            flips=len(signs),
            one_sided_p=number(np.mean(signs @ d >= d.sum() - 1e-9)),
        )
    return table


def bound(points, budget):
    options = [
        (value, label, label, 1.0)
        for label, (cost, value) in points.items()
        if cost <= budget
    ]
    for left, right in combinations(points, 2):
        if points[left][0] > points[right][0]:
            left, right = right, left
        low, a = points[left]
        high, b = points[right]
        if low < budget < high:
            f = (high - budget) / (high - low)
            options.append((a * f + b * (1 - f), left, right, f))
    value, left, right, weight = max(options)
    return {
        "value": number(value),
        "components": [left, right],
        "first_weight": number(weight),
    }


def matched(rows, name):
    row = rows[name]
    by_time = bound({k: (rows[k][8], rows[k][4]) for k in FIXED}, row[8])
    by_error = bound({k: (rows[k][1], rows[k][0]) for k in FIXED}, row[1])
    return {
        "static_utility_per100_at_most_same_mean_ms": by_time,
        "delta_utility_per100": number(row[4] - by_time["value"]),
        "static_right_at_most_same_wrong": by_error,
        "delta_right": number(row[0] - by_error["value"]),
    }


def groups_of_pairs(meta, y, task):
    labels = (0, 2) if task == "role" else (0, 1)
    groups = defaultdict(lambda: [[], []])
    for i, (event, label) in enumerate(zip(meta, y, strict=True)):
        if label not in labels:
            continue
        bucket = tuple(event[k] for k in ("speaker", "word", "ticks", "overlap"))
        groups[bucket][int(label == labels[1])].append((event["id"], i))
    pairs = [
        (a[1], b[1])
        for left, right in groups.values()
        for a, b in zip(sorted(left), sorted(right), strict=False)
    ]
    if len({i for pair in pairs for i in pair}) != 2 * len(pairs):
        raise ValueError("Shared endpoint")
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def pair_summary(meta, truth, policies, task):
    pairs = groups_of_pairs(meta, truth, task)
    result = {"pairs": len(pairs), "both_top_and_both_routed": {}}
    for name in REPORT:
        p = policies[name]
        result["both_top_and_both_routed"][name] = [
            int(np.all((prediction == truth)[pairs], axis=1).sum())
            for prediction in (p.top, p.action)
        ]
    return result


def exits(truth, p, task):
    sent = p.action != ROUTABLE[task]
    rows = []
    for eligible in (
        p.delay == 0,
        (p.delay > 0) & (p.delay < HORIZON_MS),
        p.delay == HORIZON_MS,
    ):
        selected = eligible & sent
        q = p.confidence[selected]
        ok = truth[selected] == p.action[selected]
        bins = np.minimum((q * 20).astype(int), 19)
        gap = sum(
            abs(float((ok[bins == b] - q[bins == b]).sum())) for b in np.unique(bins)
        )
        rows.append(
            [
                int(eligible.sum()),
                len(q),
                int(ok.sum()),
                mean(q),
                mean(ok),
                number(gap / len(q)) if len(q) else None,
            ]
        )
    return rows


def diagnostics(meta, gold, policies, task):
    y = gold[task]
    n = ROUTABLE[task] + 1
    values = {}
    for name in REPORT:
        p = policies[name]
        matrix = np.bincount(y.astype(int) * n + p.action, minlength=n * n).reshape(
            n, n
        )
        counts = np.bincount(p.delay // STEP_MS, minlength=HORIZON_MS // STEP_MS + 1)
        selected = np.bincount(
            p.delay[p.action != n - 1] // STEP_MS, minlength=len(counts)
        )
        details = {
            "gold_by_action": matrix.tolist()
            if task == "role"
            else matrix[:2].tolist(),
            "all_at_delay": counts.tolist(),
            "selected_at_delay": selected.tolist(),
            "calibration": exits(y, p, task),
        }
        if task == "role":
            details["passive_then_substantive"] = int(
                ((p.action == 0) & (gold["continuation"] == 1)).sum()
            )
            details["calls_on_questions"] = int(
                ((p.action != 3) & gold["question"]).sum()
            )
        values[name] = details
    return {
        "matched": pair_summary(meta, y, policies, task),
        "by_arm": values,
    }
