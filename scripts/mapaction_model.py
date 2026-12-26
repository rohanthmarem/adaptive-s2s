from __future__ import annotations

import numpy as np
from scipy.special import expit

from scripts.mapaction_data import ACTS, SPEC
from scripts.maptask_eval import match

METHOD = SPEC["model"]
TASKS = METHOD["loss"]
DIM = 18


def supervision(rows, shuffle=None):
    examples = rows
    if shuffle is not None:
        examples = [
            {**r, **{k: rows[j][k] for k in ("act", "target", "next_reply")}}
            for r, j in zip(rows, shuffle.permutation(len(rows)), strict=True)
        ]
    act = np.array([ACTS.index(r["act"]) for r in examples], np.int32)
    target = np.where(act == 0, 0, np.where(act <= 2, 1, 2))
    reply = np.array([-1 if r["next_reply"] is None else r["next_reply"] for r in examples], np.int32)
    labels = np.column_stack((target, act, reply)).astype(np.int32)
    order = {r["id"]: i for i, r in enumerate(examples)}
    pairs = np.array([(order[a], order[b]) for a, b in match(examples)], np.int32).reshape(-1, 2)
    if len(pairs) and (np.any(labels[pairs[:, 0], 0] != 1) or np.any(labels[pairs[:, 1], 0] != 0)):
        raise ValueError("Incorrect matching direction")
    return labels, pairs


def objective(logits, labels, joint=True):
    n = len(labels)
    if len(logits) < n or logits.shape[1] != DIM or (len(logits) - n) % 2:
        raise ValueError("Invalid number of pair endpoints")
    out = logits[:n]
    grad = np.zeros_like(logits)
    total = 0.0
    for column, span, weight in (
        (0, slice(0, 3), TASKS["coarse3"]),
        (1, slice(3, 16), TASKS["act13"] if joint else 0),
    ):
        if not weight:
            continue
        raw = out[:, span]
        ix = np.arange(n), labels[:, column]
        shifted = raw - raw.max(axis=1, keepdims=True)
        probs = np.exp(shifted)
        denom = probs.sum(axis=1)
        total += weight * np.mean(np.log(denom) - shifted[ix])
        probs /= denom[:, None]
        probs[ix] -= 1
        grad[:n, span] = probs * (weight / n)
    for column, head, eligible, weight in (
        (0, 16, labels[:, 0] != 2, TASKS["conditional_in_scope"] if joint else 0),
        (2, 17, labels[:, 2] >= 0, TASKS["next_reply_on_eligible"]),
    ):
        if not weight or not eligible.any():
            continue
        raw = out[eligible, head]
        y = labels[eligible, column].astype(raw.dtype)
        total += weight * np.mean(np.logaddexp(0, raw) - y * raw)
        grad[:n, head][eligible] = (expit(raw) - y) * (weight / len(raw))
    if joint and len(logits) > n:
        delta = logits[n::2, 16] - logits[n + 1 :: 2, 16]
        weight = TASKS["conditional_pair_ranking"]
        total += weight * np.logaddexp(0, -delta).mean()
        grad[n::2, 16] = -expit(-delta) * (weight / len(delta))
        grad[n + 1 :: 2, 16] = -grad[n::2, 16]
    return float(total), grad


def margins(logits, joint):
    scope = np.logaddexp(logits[:, 0], logits[:, 1]) - logits[:, 2]
    choice = logits[:, 1] - logits[:, 0]
    if joint:
        groups = np.logaddexp.reduce(logits[:, 3:6], axis=1) - np.logaddexp.reduce(logits[:, 6:16], axis=1)
        conditional = np.logaddexp(logits[:, 4], logits[:, 5]) - logits[:, 3]
        scope = (scope + groups) / 2
        choice = (choice + conditional + logits[:, 16]) / 3
    return np.column_stack((scope, choice, logits[:, 17]))


def predict(state, dense, lexical):
    wa, ws, b, w, c = state
    return np.tanh(dense @ wa + lexical @ ws + b) @ w + c


def derivatives(state, dense, lexical, labels, dropout, joint):
    wa, ws, b, w, c = state
    h = np.tanh(dense @ wa + lexical @ ws + b)
    hidden = h * dropout
    loss, grad = objective(hidden @ w + c, labels, joint)
    delta = (grad @ w.T) * dropout * (1 - h * h)
    return loss, [dense.T @ delta, lexical.T @ delta, delta.sum(0), hidden.T @ grad, grad.sum(0)]


def fit(dense, lexical, rows, mode, seed):
    rng = np.random.default_rng(seed)
    joint = mode != "direct"
    labels, pairs = supervision(rows, np.random.default_rng(10000 + seed) if mode == "shuffled" else None)
    width = METHOD["embedding"]
    size = len(rows)
    state = [
        rng.standard_normal((dense.shape[1], width), dtype=np.float32) * 0.115,
        rng.standard_normal((lexical.shape[1], width), dtype=np.float32) * 0.115,
        np.zeros(width, np.float32),
        rng.standard_normal((width, DIM), dtype=np.float32) * 0.16,
        np.zeros(DIM, np.float32),
    ]
    ema = [np.zeros_like(v) for v in state]
    second = [np.zeros_like(v) for v in state]
    losses = []
    step = 0
    count = (size + METHOD["batch"] - 1) // METHOD["batch"]
    for epoch in range(METHOD["epochs"]):
        samples = np.array_split(rng.permutation(size), count)
        matches = (
            np.array_split(rng.permutation(pairs), count) if joint else [np.empty((0, 2), np.int32)] * count
        )
        trace = []
        for ids, contrast in zip(samples, matches, strict=True):
            batch = np.concatenate((ids, contrast.ravel()))
            rate = METHOD["dropout"]
            mask = (rng.random((len(batch), width), dtype=np.float32) >= rate).astype(np.float32) / (1 - rate)
            loss, grad = derivatives(state, dense[batch], lexical[batch], labels[ids], mask, joint)
            trace.append(loss)
            step += 1
            lr = METHOD["learning_rate"] * (1 - 0.7 * (epoch / METHOD["epochs"]) ** 2)
            alpha = lr * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            for value, m, v, g in zip(state, ema, second, grad, strict=True):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                if value.ndim > 1:
                    value *= 1 - lr * METHOD["decay"]
                value -= alpha * m / (np.sqrt(v) + 1e-8)
        losses.append(float(np.mean(trace)))
    if not np.isfinite(losses).all() or not all(np.isfinite(v).all() for v in state):
        raise ValueError("Nonfinite optimization")
    return state, losses
