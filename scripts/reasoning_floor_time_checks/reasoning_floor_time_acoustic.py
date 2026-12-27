from __future__ import annotations

import numpy as np
from reasoning_floor_time.reasoning_floor_time_controls import group_mean
from reasoning_floor_time.reasoning_floor_time_metrics import number
from reasoning_floor_time.reasoning_floor_time_policy import PRICE, ROUTABLE, Decisions

from .reasoning_floor_time_boundaries import AFTER, descriptors

THRESHOLDS = (0.67, 0.70, 0.75, 0.80, 0.85, 0.90)
MARGINS = (0.02, 0.05, 0.10, 0.20)
SHRINK = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
CLOCKS = tuple(range(0, 161, 20))
STATIC = tuple(f"audio{ms}" for ms in CLOCKS)
ADAPT = tuple(f"margin{int(100 * m)}" for m in MARGINS)
DIAGNOSTIC = (
    "direct0",
    "direct20",
    "direct160",
    "tree20",
    "tree160",
    "exact",
    *STATIC,
    "audio_exact",
    *ADAPT,
)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -24, 24)))


def log_odds(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def likelihood(x, y):
    center = x.mean(0, dtype=np.float64).astype(np.float32)
    scale = np.minimum(1 / np.maximum(x.std(0), 1e-6), 8)
    z = normalize(x, center, scale)
    width = z.shape[1]
    bound = np.zeros((width, width))
    for start in range(0, len(x), 512):
        block = z[start : start + 512]
        bound += block.T @ block
    bound *= 0.25 / len(x)
    ridge = 0.01
    bound.flat[:: width + 1] += ridge
    bound[0, 0] -= ridge
    step = np.linalg.inv(bound).astype(np.float32)
    w = np.zeros(width, np.float32)
    w[0] = log_odds(y.mean())
    for _ in range(32):
        residual = sigmoid(z @ w) - y
        g = z.T @ residual / len(x)
        g[1:] += ridge * w[1:]
        w -= step @ g
    if not np.isfinite(w).all():
        raise ValueError("Unstable acoustic evidence")
    return center, scale, w


def normalize(x, center, scale):
    return np.column_stack(
        (np.ones(len(x), np.float32), np.clip((x - center) * scale, -5, 5))
    )


def correction(raw, overlap, params, horizon):
    center, scale, w, base = params
    x = descriptors(raw, horizon, overlap)
    return normalize(x, center, scale) @ w - base[overlap.astype(np.int8)]


def train(raw, meta, cal_audio, cal_meta, prior):
    over = meta["overlap"]
    y = (meta["onset"] < AFTER).astype(np.float32)
    base = np.array([log_odds(y[over == b].mean()) for b in (False, True)], np.float32)
    hold = (cal_meta["onset"] < AFTER).astype(np.float32)
    values = []
    for j in range(1, AFTER + 1):
        x = descriptors(raw, j, over)
        data = (*likelihood(x, y), base)
        residual = correction(cal_audio, cal_meta["overlap"], data, j)

        def entropy(s, residual=residual):
            z = log_odds(prior) + s * residual
            return float(np.mean(np.logaddexp(0, z) - hold * z))

        choice = min(SHRINK, key=entropy)
        values.append((data, choice))
        del x
    return values


def evidence(raw, overlap, prior, parameters):
    base = log_odds(prior)
    result = [prior]
    for horizon, (params, shrink) in enumerate(parameters, 1):
        residual = correction(raw, overlap, params, horizon)
        result.append(sigmoid(base + shrink * residual))
    return np.column_stack(result)


def branches(scores, task):
    weight = scores["onset"].astype(float)
    occupied = weight[:, :-1]
    conditional = occupied / occupied.sum(1, keepdims=True)
    active = np.einsum("nt,ntk->nk", conditional, scores[task][:, :-1])
    quiet = scores[task][:, -1].astype(float)
    return quiet, active


def release(p, routable, q):
    return np.where(p[:, :routable].max(1) >= q, p[:, :routable].argmax(1), routable)


def action(p, delay, n, q):
    return Decisions(
        release(p, n, q),
        np.broadcast_to(delay, (len(p),)),
        p.argmax(1),
        p[:, :n].max(1),
    )


def acoustic_policies(scores, prob, task, q):
    n = ROUTABLE[task]
    a, b = branches(scores, task)
    agree = release(a, n, q) == release(b, n, q)
    current = a[:, None, :] + prob[..., None] * (b - a)[:, None, :]
    result = {
        name: action(current[:, i], 20 * i, n, q) for i, name in enumerate(STATIC)
    }
    t = np.where(agree, 0, AFTER)
    rows = np.arange(len(t))
    result["audio_exact"] = action(current[rows, t], 20 * t, n, q)
    if not np.array_equal(result["audio_exact"].action, result["audio160"].action):
        raise ValueError("Convex mixture lost the fixed-horizon decision")
    conf = current[:, :, :n].max(-1)
    for name, margin in zip(ADAPT, MARGINS, strict=True):
        possible = np.abs(conf - q) >= margin
        possible[:, 0] |= agree
        possible[:, -1] = True
        t = possible.argmax(1)
        result[name] = action(current[rows, t], 20 * t, n, q)
    return result


def oracle(scores, first, task, q):
    n = ROUTABLE[task]
    rows = np.arange(len(scores))
    out = {}
    for t in (0, 1, AFTER):
        p = scores[task + "_bit"][rows, t, (first < t).astype(int)]
        out["direct" + str(t * 20)] = action(p, t * 20, n, q)
    leaves = scores[task].astype(float)
    mass = scores["onset"].astype(float)
    eligible = leaves[:, :, :n]
    acts = np.where(eligible.max(-1) >= q, eligible.argmax(-1), n)
    same = acts == acts[:, -1:]
    stop = np.logical_and.accumulate(same[:, ::-1], axis=1)[:, ::-1].argmax(1)
    terminal = leaves[rows, first]
    out["tree160"] = action(terminal, 160, n, q)
    quiet20 = (
        np.einsum("nt,ntk->nk", mass[:, 1:], leaves[:, 1:])
        / mass[:, 1:].sum(1)[:, None]
    )
    out["tree20"] = action(
        np.where((first == 0)[:, None], leaves[:, 0], quiet20), 20, n, q
    )
    delay = np.minimum(stop, first + 1)
    closed = np.cumsum((leaves * mass[..., None])[:, ::-1], axis=1)[:, ::-1]
    conditional = closed[rows, stop] / closed[rows, stop].sum(1)[:, None]
    out["exact"] = action(
        np.where((first < stop)[:, None], terminal, conditional), 20 * delay, n, q
    )
    if not np.array_equal(out["exact"].action, out["tree160"].action):
        raise ValueError("Inconsistent terminal decision")
    return out


def choose(scores, prob, meta, truth, task):
    y = truth[task]
    group = meta["team"]
    n = ROUTABLE[task]
    rows = []
    for q in THRESHOLDS:
        policies = acoustic_policies(scores, prob, task, q) | oracle(
            scores, meta["onset"], task, q
        )
        for name, p in policies.items():
            reward = np.where(p.action == n, 0, np.where(p.action == y, 1, -3))
            net = 100 * group_mean(group, reward - PRICE * p.delay / 160)
            rows.append((net, q, name))

    def best(names):
        score, q, name = min(
            (r for r in rows if r[2] in names), key=lambda r: (-r[0], -r[1], r[2])
        )
        return {"name": name, "threshold": q, "calibration_net_per100": number(score)}

    return {
        "adaptive": best(ADAPT),
        "constant": best(STATIC),
        "oracle_constant": best(
            ("direct0", "direct20", "direct160", "tree20", "tree160")
        ),
        "exact": best(("exact",)),
        "audio_exact": best(("audio_exact",)),
        "immediate": best(("direct0",)),
    }
