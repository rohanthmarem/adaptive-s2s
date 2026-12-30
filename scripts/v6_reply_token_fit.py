from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import logsumexp

from scripts import v6_reply_token as rt
from scripts.reasoning_direct_store import digest
from scripts.v6_reply_token import AXES, DIM, LIMIT, LIMITS, RAW, STYLES, WIDTH, check


@dataclass(frozen=True)
class Examples:
    features: np.ndarray
    labels: np.ndarray
    roots: tuple[str, ...]
    contexts: tuple[tuple[int, ...], ...]
    replies: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        n = len(self.roots)
        rt.matrix(self.features, (n, WIDTH))
        check(self.labels.shape == (n, 3) and self.labels.dtype.kind in "iu"
              and not np.ma.isMaskedArray(self.labels), "train_labels")
        for col, axis in zip(self.labels.T, AXES, strict=True):
            check(np.all((0 <= col) & (col < axis.stop - axis.start)), "style_index")
        check(n > 0 and len(self.contexts) == len(self.replies) == n
              and all(self.roots) and all(rt.lexical(p) == p for p in self.contexts + self.replies),
              "training_rows")


def objective(coefficients, x, y, weights):
    params = coefficients.reshape(-1, y.shape[1])
    pred = x @ params[1:] + params[0]
    error = pred - y
    loss = 0.5 * np.square(params[1:]).sum()
    for axis in AXES:
        logits = pred[:, axis]
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        loss -= np.sum(weights[:, None] * y[:, axis] * logp)
        error[:, axis] = np.exp(logp) - y[:, axis]
    loss += 0.5 * np.sum(weights[:, None] * np.square(error[:, STYLES:]))
    error *= weights[:, None]
    grad = np.vstack((error.sum(axis=0), x.T @ error + params[1:]))
    return float(loss), grad.ravel()


def optimize(x, y, weights):
    check(x.shape[0] == len(y) == len(weights) and y.shape[1] in (STYLES, DIM)
          and np.all(weights > 0) and np.isfinite(y).all(), "objective_inputs")
    result = minimize(objective, np.zeros((x.shape[1] + 1) * y.shape[1]), args=(x, y, weights),
                      method="L-BFGS-B", jac=True,
                      options={"maxiter": 240, "maxcor": 6, "ftol": 1e-11, "gtol": 1e-6})
    loss, gradient = objective(result.x, x, y, weights)
    stationary = float(np.abs(gradient).max())
    check(np.isfinite(loss) and np.isfinite(result.x).all() and stationary <= 0.005, "stationarity")
    return result.x.reshape(-1, y.shape[1]), {
        "iterations": int(result.nit), "max_abs_gradient": stationary, "loss": loss,
        "optimizer_success": bool(result.success),
    }


def acoustic_fit(features, targets):
    check(np.all(targets.sum(axis=0) > 0), "empty_acoustic_class")
    center = features.mean(axis=0)
    std = features.std(axis=0)
    scale = np.divide(1, std, out=np.zeros_like(std), where=std > 1e-12)
    x = rt.normalize(features, center, scale)
    coeff, audit = optimize(x, targets, np.ones(len(features)))
    return {"center": center, "scale": scale, "acoustic": coeff}, audit


def crossfit(data):
    folds = np.array([int(digest(["P80_oof", k]), 16) % 5 for k in data.roots])
    labels = np.column_stack([np.eye(a.stop - a.start)[y]
                              for y, a in zip(data.labels.T, AXES, strict=True)])
    prior = labels.sum(axis=0) + 1.0
    for axis in AXES:
        prior[axis] /= prior[axis].sum()
    observed = np.empty_like(labels)
    audit = []
    for k in range(5):
        mask = folds == k
        check(mask.any() and (~mask).any(), "empty_fold")
        fold, report = acoustic_fit(data.features[~mask], labels[~mask])
        test = rt.normalize(data.features[mask], fold["center"], fold["scale"])
        observed[mask] = rt.probabilities(test @ fold["acoustic"][1:] + fold["acoustic"][0])
        audit.append(report | {"held": int(mask.sum())})
    state, final = acoustic_fit(data.features, labels)
    x = rt.normalize(data.features, state["center"], state["scale"])
    design = np.column_stack((np.ones(len(x)), observed))
    penalty = np.diag([0.0] + [0.001] * STYLES)
    regression = np.linalg.solve(design.T @ design + penalty, design.T @ x)
    residual = x - design @ regression
    values, vectors = np.linalg.eigh((residual.T @ residual) / len(x))
    check(values[-RAW] > 1e-12, "deficient_acoustic_rank")
    basis = vectors[:, :-RAW-1:-1] / np.sqrt(values[:-RAW-1:-1])
    basis *= np.sign(basis[np.abs(basis).argmax(axis=0), np.arange(RAW)])
    raw = np.clip(residual @ basis, -4.0, 4.0)
    performance = [float(np.mean(np.argmax(observed[:, s], axis=1) == y))
                   for s, y in zip(AXES, data.labels.T, strict=True)]
    state.update(regression=regression, basis=basis, prior=prior)
    return state, np.column_stack((labels, raw)), {
        "folds": audit, "refit": final, "oof_axis_accuracy": performance,
        "pc_eigenvalues": values[:-RAW-1:-1].tolist(),
    }


def dictionary(contexts, responses):
    counts = [Counter() for _ in LIMITS]
    for context, reply in zip(contexts, responses, strict=True):
        for seq, block in ((context, 0), (reply[:LIMIT], 2)):
            for key in set(rt.terms(seq, block)):
                counts[key[0]][key] += 1
    vocab = []
    for entries, limit in zip(counts, LIMITS, strict=True):
        good = [key for key, count in entries.items() if count >= 2]
        vocab.extend(sorted(good, key=lambda k: (-entries[k], k))[:limit])
    check(vocab, "empty_dictionary")
    return {key: i for i, key in enumerate(vocab)}


def prefix_matrix(contexts, replies, vocab):
    from array import array

    values = array("d")
    columns = array("i")
    offsets = array("i", [0])
    rows = []
    weights = []

    def vector(seq, block):
        norm = rt.divisor(len(seq))
        counts = Counter(vocab[key] for key in rt.terms(seq, block) if key in vocab)
        return [(k, c / norm) for k, c in sorted(counts.items())]

    for ix, (context, reply) in enumerate(zip(contexts, replies, strict=True)):
        shared = vector(context, 0)
        steps = min(LIMIT, len(reply)) + 1
        for t in range(steps):
            for col, value in shared + vector(reply[:t], 2):
                columns.append(col)
                values.append(value)
            offsets.append(len(columns))
            rows.append(ix)
            weights.append(1.0 / steps)
    x = csr_matrix((np.asarray(values), np.asarray(columns), np.asarray(offsets)),
                   shape=(len(rows), len(vocab)))
    check(x.has_canonical_format and np.allclose(np.bincount(rows, weights=weights), 1), "prefix_weights")
    return x, np.asarray(rows), np.asarray(weights)


def fit(data):
    state, targets, audit = crossfit(data)
    vocab = dictionary(data.contexts, data.replies)
    x, rows, weights = prefix_matrix(data.contexts, data.replies, vocab)
    critic, details = optimize(x, targets[rows], weights)
    state.update(dictionary=np.asarray(list(vocab), np.int64), critic=critic)
    head = rt.Head(state)
    for i in range(min(4, len(data.roots))):
        token = head.prepare(data.features[i], data.contexts[i])
        positions = np.flatnonzero(rows == i)
        direct = x[positions] @ critic[1:] + critic[0]
        scores = [head.evidence(token, data.replies[i][:t]) for t in range(len(positions))]
        check(np.allclose(scores, head._evidence(token, direct), rtol=0, atol=1e-10), "prefix_parity")
    return state, {
        "acoustic": audit, "critic": details, "rows": len(data.roots),
        "components": len(set(data.roots)), "prefixes": int(len(rows)),
        "dictionary": np.bincount(state["dictionary"][:, 0], minlength=4).tolist(),
        "state_bytes": sum(v.nbytes for v in state.values()), "prefix_parity": True,
    }
