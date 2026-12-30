from __future__ import annotations

from collections import defaultdict
from itertools import product

import numpy as np

from scripts import v6_local_choice_fit as support
from scripts import v6_update_choice as model


def histories(pairs, indices):
    grouped = defaultdict(dict)
    for pair, index in zip(pairs, indices, strict=True):
        requests = grouped[pair.sentences]
        if (
            not pair.request or pair.request in requests or len(pair.sentences) < 2
            or not all(pair.sentences) or not 0 <= index < len(pair.sentences)
        ):
            raise ValueError("Invalid or duplicate intervention")
        requests[pair.request] = index
    if not grouped or any(len(g) != 2 for g in grouped.values()):
        raise ValueError("Expected two requests per training history")
    texts = tuple(sorted(grouped))
    labels = []
    for text in texts:
        i, j = grouped[text].values()
        labels.append(i if i == j else -1)
    if not 0 < labels.count(-1) < len(labels):
        raise ValueError("Expected stable and switched support")
    return texts, np.asarray(labels, np.int64)


def targets(texts, labels):
    rng = np.random.Generator(np.random.PCG64(68031))
    status = rng.permutation(labels >= 0)
    pairs = []
    for text, label, shared in zip(texts, labels, status, strict=True):
        noise = rng.integers(len(text)) if shared else -1
        pairs.append(np.arange(len(text))[:, None] == (label, noise))
    return np.vstack(pairs)


def _ridge(matrix, positives):
    if (
        matrix.ndim != 2 or positives.shape != (len(matrix),) or positives.dtype != np.bool_
        or not positives.any() or positives.all() or not np.isfinite(matrix).all()
    ):
        raise ValueError("Both classes and finite aligned features are required")
    weights = np.where(positives, 1 / (3 * positives.sum()), 2 / (3 * (~positives).sum()))
    y = np.where(positives, 1.0, -1.0)
    center = weights @ matrix
    scale = np.maximum(np.sqrt(weights @ (matrix - center) ** 2), 0.1)
    z = (matrix - center) / scale
    mean = weights @ y
    weighted = z.T * weights
    slope = np.linalg.solve(weighted @ z + 0.1 * np.eye(z.shape[1]), weighted @ (y - mean)) / scale
    return np.append(slope, mean - center @ slope)


def learn(primary, texts, labels, *, rows):
    vocabulary = sorted({word for history in texts for s in history for word in s})
    _, scores = model.base.project(primary, vocabulary, rows)
    design = np.vstack([
        model.signals(primary, sentences, scores, mask_peak=peak, mask_parallel=parallel)
        for peak, parallel in product((False, True), repeat=2)
        for sentences in texts
    ])
    y = np.tile(targets(texts, labels), (4, 1))
    weights = np.zeros((model.WIDTH + 1, len(model.GATES)))
    for j, name in enumerate(model.GATES):
        columns = model.SUBSETS[name]
        solution = _ridge(design[:, columns], y[:, int(name == "shuffled_gate")])
        weights[[*columns, -1], j] = solution
    model.validate(model.State(primary, weights))
    return weights


def train(primary, lexical, rows):
    pairs = support.development()
    texts, labels = histories(pairs, support.supervise(pairs)[0])
    if len(pairs) != 640 or len(texts) != 320 or np.count_nonzero(labels >= 0) != 64:
        raise ValueError("Incomplete P49 training contrasts")
    return {
        "primary": learn(primary, texts, labels, rows=rows),
        "lexical": learn(lexical, texts, labels, rows=None),
    }
