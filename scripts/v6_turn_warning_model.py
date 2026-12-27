from __future__ import annotations

import math
import time

import numpy as np

from scripts.v6_turn_warning_data import ARMS, CFG, require

MODEL = CFG["model"]
BASE = ("log", "words", "cheap", "cheap_history")
SPECS = {
    "log_and_history": ("log",),
    "log_history_words": ("log", "words"),
    "base": BASE,
    "past": (*BASE, "joint_past"),
    "lag": (*BASE, "joint_past", "lag"),
    **{name: (*BASE, name + "_past", name) for name in ARMS},
}


def weight(ids):
    keys, index, size = np.unique(ids, return_inverse=True, return_counts=True)
    return 1.0 / (len(keys) * size[index])


def direct(a, b):
    return float(np.sum(a * b))


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def loss_grad(beta, x, y, w, penalty):
    logits = beta[0] + np.einsum("ij,j->i", x, beta[1:], optimize=False)
    residual = w * (sigmoid(logits) - y)
    objective = direct(
        w, np.logaddexp(0.0, logits) - y * logits
    ) + 0.5 * penalty * direct(beta[1:], beta[1:])
    gradient = np.empty_like(beta)
    gradient[0] = residual.sum()
    gradient[1:] = (
        np.einsum("i,ij->j", residual, x, optimize=False) + penalty * beta[1:]
    )
    return objective, gradient


def inverse_gradient(gradient, pairs):
    q = gradient.copy()
    alpha = []
    for s, d, r in reversed(pairs):
        a = r * direct(s, q)
        q -= a * d
        alpha.append(a)
    if pairs:
        s, d, _ = pairs[-1]
        q *= direct(s, d) / direct(d, d)
    for (s, d, r), a in zip(pairs, reversed(alpha), strict=True):
        q += s * (a - r * direct(d, q))
    return q


def fit(x, y, w):
    prevalence = direct(w, y)
    require(0 < prevalence < 1, "Both outcomes required")
    beta = np.zeros(x.shape[1] + 1)
    beta[0] = math.log(prevalence / (1 - prevalence))
    pairs = []
    value, gradient = loss_grad(beta, x, y, w, MODEL["lambda"])
    for k in range(MODEL["max_iterations"] + 1):
        if np.max(np.abs(gradient)) < MODEL["tolerance"]:
            return beta, k
        step = inverse_gradient(gradient, pairs)
        slope = direct(step, gradient)
        require(slope > 0, "No descent")
        rate = 1.0
        while True:
            candidate = beta - rate * step
            updated, new_grad = loss_grad(candidate, x, y, w, MODEL["lambda"])
            if updated <= value - 1e-4 * rate * slope:
                break
            rate *= 0.5
            require(rate > 1e-12, "Step failed")
        s = candidate - beta
        d = new_grad - gradient
        curvature = direct(s, d)
        if curvature > 1e-15:
            pairs.append((s, d, 1.0 / curvature))
            pairs = pairs[-10:]
        beta, value, gradient = candidate, updated, new_grad
    raise ValueError("Ridge fit did not converge")


def scale(raw, w):
    train = raw[: len(w)]
    valid = np.isfinite(train)
    mass = np.sum(w[:, None] * valid, axis=0)
    wtd = w[:, None] / np.maximum(1e-15, mass)
    mean = np.sum(wtd * np.where(valid, train, 0), axis=0)
    centered = np.where(np.isfinite(raw), raw - mean, 0)
    deviation = np.sqrt(np.sum(wtd * centered[: len(w)] ** 2, axis=0))
    standardized = centered / np.maximum(deviation, CFG["features"]["scale_floor"])
    standardized[:, deviation < CFG["features"]["scale_floor"]] = 0
    return np.clip(standardized, -5.0, 5.0) / math.sqrt(raw.shape[1])


def design(blocks, idx, w, spec):
    width = sum(blocks[k].shape[1] for k in spec)
    table = np.empty((len(idx), width))
    start = 0
    for name in spec:
        raw = blocks[name][idx]
        stop = start + raw.shape[1]
        table[:, start:stop] = raw if name == "words" else scale(raw, w)
        start = stop
    return table


def timed_predictions(x, beta):
    start = time.perf_counter_ns()
    values = beta[0] + np.einsum("ij,j->i", x, beta[1:], optimize=False)
    batched = sigmoid(values)
    elapsed = time.perf_counter_ns() - start
    separate = []
    for row, expected in zip(x, batched, strict=True):
        begin = time.perf_counter_ns()
        prediction = sigmoid(beta[0] + direct(row, beta[1:]))
        separate.append(time.perf_counter_ns() - begin)
        require(abs(prediction - expected) < 1e-12, "Single-opportunity score differs")
    return batched, (elapsed, separate)


def forecast(blocks, train, test, training_labels, training_call):
    require(
        len(train) == len(training_labels) == len(training_call), "Bad training split"
    )
    w = weight(training_call)
    n = len(train)
    idx = np.r_[train, test]
    rows = {"training_prevalence": np.full(len(test), direct(w, training_labels))}
    iterations = {}
    cost = {}
    for name, spec in SPECS.items():
        x = design(blocks, idx, w, spec)
        beta, iterations[name] = fit(x[:n], training_labels, w)
        rows[name], cost[name] = timed_predictions(x[n:], beta)
        del x
    require(
        list(rows) == MODEL["controls"]
        and all(
            np.isfinite(p).all() and ((p > 0) & (p < 1)).all() for p in rows.values()
        ),
        "Invalid probabilities",
    )
    return rows, iterations, cost


def days(data, fixed):
    require(
        np.array_equal(np.unique(data.day), np.arange(7)), "Incomplete date coverage"
    )
    for day in [4] if fixed else range(2, 7):
        fit_ids = np.flatnonzero((data.day < day) & (data.target >= 0))
        held = np.flatnonzero(data.day >= day if fixed else data.day == day)
        require(
            data.day[fit_ids].max() < data.day[held].min()
            and not set(data.call[fit_ids]) & set(data.call[held]),
            "Future or repeated call leak",
        )
        yield fit_ids, held


def rolling(data, fixed=False):
    table = {name: np.full(len(data.call), np.nan) for name in MODEL["controls"]}
    audit = []
    coverage = np.zeros(len(data.call), int)
    timings = CounterTimes()
    for train, test in days(data, fixed):
        started = time.monotonic()
        rows, steps, ns = forecast(
            data.blocks, train, test, data.target[train], data.call[train]
        )
        elapsed = time.monotonic() - started
        for name, scores in rows.items():
            table[name][test] = scores
        coverage[test] += 1
        audit.append(
            {
                "fit_calls": len(set(data.call[train])),
                "fit_rows": len(train),
                "held_calls": len(set(data.call[test])),
                "all_opportunities": len(test),
                "steps": steps,
            }
        )
        timings.add(ns, elapsed, len(test))
    anchor = data.day >= (4 if fixed else 2)
    expected = CFG["partition"][
        "voice_transport_calls" if fixed else "voice_test_calls"
    ]
    require(
        np.array_equal(coverage, anchor.astype(int))
        and len(set(data.call[anchor])) == expected,
        "Missing anchors",
    )
    return table, audit, timings.summary()


class CounterTimes:
    def __init__(self):
        self.times = {}
        self.single = {}
        self.wall = 0.0
        self.rows = 0

    def add(self, ns, elapsed, count):
        self.wall += elapsed
        self.rows += count
        for key, (nanos, single) in ns.items():
            self.times[key] = self.times.get(key, 0) + nanos
            self.single.setdefault(key, []).extend(single)

    def summary(self):
        return {
            "fit_predict_seconds": round(self.wall, 6),
            "opportunities_per_arm": self.rows,
            "single_normalized_dot_sigmoid_us_p50_p95": {
                k: (np.quantile(v, [0.5, 0.95]) / 1000).round(4).tolist()
                for k, v in self.single.items()
            },
            "batched_dot_sigmoid_us_per_opportunity": {
                k: round(v / (1000 * self.rows), 5) for k, v in self.times.items()
            },
        }
