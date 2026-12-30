from time import perf_counter

import numpy as np

from inkling_duplex.policy_audition_reader import (
    attend, decomposed, listen, read_request, simplex, softmax, task_features, token_features,
)
from inkling_duplex.reasoning_audition import WIDTH, moments, text_features
from inkling_duplex.reasoning_gain import finite
from scripts.policy_audition_reader_design import SEED
from scripts.reasoning_audition_fit import instruction_fit, instruction_predict
from scripts.reasoning_gain_store import check, digest


class Adam:
    def __init__(self, shape, rate, penalty):
        self.weights = np.zeros(shape)
        self.first = np.zeros(shape)
        self.second = np.zeros(shape)
        self.step = 0
        self.rate = rate
        self.penalty = penalty

    def update(self, gradient):
        self.step += 1
        g = finite(gradient, self.weights.shape) + self.penalty * self.weights
        self.first = 0.9 * self.first + 0.1 * g
        self.second = 0.999 * self.second + 0.001 * np.square(g)
        m = self.first / (1 - 0.9 ** self.step)
        v = self.second / (1 - 0.999 ** self.step)
        self.weights -= self.rate * m / (np.sqrt(v) + 1e-8)


def residual(features, base, targets, *, steps, rate, penalty, guard):
    n, width = targets.shape
    prior = np.log(np.maximum(simplex(base, width), 1e-12))
    expected = simplex(targets, width)
    check(len(base) == len(features) == n, "Residual alignment")
    optimizer = Adam((features.shape[1], width), rate, penalty)
    for i in range(steps):
        if i % 20 == 0:
            guard()
        prob = softmax(prior + features @ optimizer.weights)
        optimizer.update(features.T @ (prob - expected) / n)
    return optimizer.weights


def pointer_gradient(logits, start, rows, mentions):
    n = len(start)
    columns = np.arange(2)
    correct = start[:, None] + mentions[:, (0, 2)]
    rejected = start[:, None] + mentions[:, (1, 3)]
    prob = attend(logits, start, rows)
    gap = logits[rejected, columns] - logits[correct, columns]
    contrast = np.exp(-np.logaddexp(0.0, -gap))
    loss = (np.logaddexp(0.0, gap) - np.log(np.maximum(prob[correct, columns], 1e-300))).sum() / n
    prob[correct, columns] -= 1 + contrast
    prob[rejected, columns] += contrast
    return loss, prob / n


def filler_gradient(logits, targets):
    n = len(targets)
    gradient = np.zeros_like(logits)
    for values, columns in ((targets[:, :2], slice(0, 4)), (targets[:, 2:], slice(4, 6))):
        rows = np.arange(2 * n).reshape(n, 2) + (0 if columns.start == 0 else 2 * n)
        probs = softmax(logits[rows.ravel(), columns])
        probs[np.arange(2 * n), values.ravel()] -= 1
        gradient[rows.ravel(), columns] = probs / (2 * n)
    return gradient


def batch_tokens(offsets, lengths, indices):
    counts = lengths[indices].astype(np.int64)
    intercept = offsets[indices] - (np.cumsum(counts) - counts)
    return np.repeat(intercept, counts) + np.arange(counts.sum())


def fit_reader(text, positions, guard):
    lengths, mentions, targets = (text[k] for k in ("lengths", "mentions", "targets"))
    n = len(lengths)
    check(
        n == 1536 and lengths.shape == (n,) and lengths.dtype.kind in "iu"
        and lengths.min() > 0 and lengths.max() <= 224 and len(positions) == int(lengths.sum())
        and mentions.shape == targets.shape == (n, 4) and mentions.dtype.kind == targets.dtype.kind == "i"
        and (mentions >= 0).all() and (mentions < lengths[:, None]).all()
        and (np.diff(np.sort(mentions, axis=1), axis=1) > 0).all()
        and (targets >= 0).all() and (targets < [4, 4, 2, 2]).all()
        and (targets[:, 0] != targets[:, 1]).all() and (targets[:, 2] != targets[:, 3]).all(),
        "Pointer training inputs",
    )
    offsets = np.cumsum(lengths) - lengths
    pointer = Adam((3 * WIDTH, 2), 0.003, 0.001)
    filler = Adam((2 * WIDTH, 6), 0.003, 0.001)
    rng = np.random.default_rng(SEED)
    losses = []
    for _ in range(16):
        epoch = []
        for batch in rng.permutation(n).reshape(-1, 32):
            guard()
            h, e, start, rows = token_features(positions[batch_tokens(offsets, lengths, batch)], lengths[batch])
            slots = mentions[batch]
            loss, delta = pointer_gradient(h @ pointer.weights, start, rows, slots)
            pointer.update(h.T @ delta)
            indices = start[:, None] + slots
            values = e[np.concatenate((indices[:, :2].ravel(), indices[:, 2:].ravel()))]
            filler.update(values.T @ filler_gradient(values @ filler.weights, targets[batch]))
            epoch.append(loss)
        losses.append(float(np.mean(epoch)))
    reader = {"pointer": pointer.weights, "filler": filler.weights, "joint": np.zeros((15, 8))}
    marginals = []
    for first in range(0, n, 32):
        guard()
        chosen = slice(first, first + 32)
        start = offsets[first]
        window = positions[start:start + lengths[chosen].sum()]
        marginals.append(read_request(window, lengths[chosen], reader)["decomposed"])
    post = np.concatenate(marginals).reshape(-1, 4, 2)
    base, features = decomposed(post.sum(2), post.sum(1))
    labels = targets[:, 0] * 2 + targets[:, 2]
    reader["joint"] = residual(
        features, base, np.eye(8)[labels], steps=200, rate=0.03, penalty=0.005, guard=guard,
    )
    pred = softmax(np.log(np.maximum(base, 1e-12)) + features @ reader["joint"])
    return reader, {
        "pointer_first_loss": losses[0], "pointer_last_loss": losses[-1],
        "decomposed_joint_hits": int((base.argmax(1) == labels).sum()),
        "reader_joint_hits": int((pred.argmax(1) == labels).sum()), "reader_total": n,
    }


def with_other(mass):
    votes = finite(mass, (len(mass), 4))
    check(np.min(votes) >= 0 and (votes.sum(1) <= 1.000001).all(), "Invalid vote share")
    result = np.column_stack((votes, np.maximum(0.0, 1 - votes.sum(1))))
    return result / result.sum(1, keepdims=True)


def fit_listener(data, bridge, guard):
    x, y, ticks = (data[k] for k in ("x", "y", "ticks"))
    check(x.shape == (1409, 960) and len(np.unique(x, axis=0)) == 1409, "Non-unique training views")
    target = with_other(data["votes"])
    raw, _, features = listen(x, y, ticks, bridge | {"listener": np.zeros((25, 5))})
    design = np.column_stack((np.ones(len(raw)), features))
    bridge["listener"] = residual(
        design, raw, target, steps=300, rate=0.02, penalty=0.01, guard=guard,
    )
    bridge["prior"] = target.mean(0)
    _, calibrated, _ = listen(x, y, ticks, bridge)
    return calibrated, {
        "train_clips": len(target), "raw_train_brier": float(np.square(raw - target).sum(1).mean()),
        "train_brier": float(np.square(calibrated - target).sum(1).mean()),
    }


def action_rows(pairs, votes, post):
    n = len(pairs)
    check(
        pairs.shape == (n, 2) and pairs.dtype.kind in "iu" and pairs.min() >= 0 and pairs.max() < len(post)
        and (pairs[:, 0] != pairs[:, 1]).all() and len(np.unique(np.sort(pairs, axis=1), axis=0)) == n
        and len(votes) == len(post), "Training pair identity",
    )
    a, b = np.repeat(np.concatenate((pairs, pairs[:, ::-1])), 8, axis=0).T
    label = np.tile(np.arange(8), n * 2)
    goals = label // 2
    values = np.column_stack((votes[a, goals], votes[b, goals], np.array([0.2, 0.6])[label % 2]))
    return np.eye(8)[label], post[a], post[b], values


def distill(features, utilities, mean, readout):
    n, width = features.shape
    check(n > 0 and (features[:, 0] == 1).all(), "Missing utility intercept")
    x, y = finite(features, (n, width)), finite(utilities, (n, 3))
    matrix = finite(readout, (67, WIDTH))
    base = finite(mean, (WIDTH,)) @ matrix.T
    targets = (y - y.mean(1, keepdims=True)) / 0.10
    penalty = np.eye(width) * (0.001 * n)
    penalty[0, 0] = 0
    coefficients = np.linalg.solve(x.T @ x + penalty, x.T @ targets)
    residuals = np.zeros((width, len(matrix)))
    residuals[:, :3] = coefficients
    residuals[0, :3] += base[3:].max() + 8 - base[:3]
    weights = residuals @ np.linalg.solve(matrix @ matrix.T, matrix)
    error = float(np.max(np.abs(weights @ matrix.T - residuals)))
    check(error < 1e-6, "Insufficient tied projection rank")
    return {"weights": weights, "analytic": coefficients}, {
        "projection_max_abs": error, "support_target": float(base[3:].max() + 8),
        "train_logit_mse": float(np.square(x @ coefficients - targets).mean()), "features": width,
    }


def fit(data, text, positions, old, guard):
    start = perf_counter()
    check(
        text["tokens"] == old["tokens"] and text["prefix"] == old["prefix"]
        and set(text["request_hashes"]).isdisjoint(old["request_hashes"])
        and len(set(text["request_hashes"])) == 1536 and text["h"].shape == (1536, WIDTH)
        and text["h"].dtype == np.float16 and len(data["pairs"]) == 3520,
        "Cross-study training identity",
    )
    reader, report = fit_reader(text, positions, guard)
    guard()
    stats = moments(text["h"])
    context = text_features(text["h"], stats)
    truth = text["targets"][:, (0, 2)]
    ridge = instruction_fit(context, truth)
    guess = instruction_predict(context, ridge)
    bridge = {
        "tokens": text["tokens"], "chat": text["chat"], "prefix": text["prefix"],
        "request_hashes": text["request_hashes"], "mean": stats["mean"], "reader": reader,
        "audio_stats": old["moments"]["full"], "factors": old["factors"], "text": stats, "ridge": ridge,
    }
    guard()
    calibrated, audio_report = fit_listener(data, bridge, guard)
    joint, a, b, targets = action_rows(data["pairs"], data["votes"], calibrated)
    check(targets.shape == (56320, 3), "Training support")
    for name in ("fixed", "learned"):
        guard()
        x = task_features(joint, a, b, learned=name == "learned")
        bridge[name], report[name] = distill(x, targets, bridge["mean"], text["readout"])
    report.update(
        fit_s=perf_counter() - start, seed=SEED, ridge_joint_hits=int((guess == truth).all(1).sum()),
        balanced_action_examples=len(targets), trained_reader_sha256=digest(reader),
    )
    return bridge, report | audio_report
