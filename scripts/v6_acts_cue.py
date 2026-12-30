from __future__ import annotations

import numpy as np

from scripts.v6_tone_memory_data import TRAIN_SCRIPTS, VOICES

ARMS = {"matched": 5, "small": 1, "wide": 2, "shuffled": 5}
WIDTH = 192
SEED = 57061
FOLDS = 5
RIDGE = 2.0
LIMIT = 32.0


def _check_views(x):
    if (
        not isinstance(x, np.ndarray)
        or x.dtype != np.float32
        or x.ndim != 3
        or x.shape[1:] != (5, WIDTH)
        or not len(x)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite terminal projections, float32 [N,5,192]")


def _training(bank):
    inv = bank.inventory
    if inv.split != "development" or len(inv.actors) != len(set(inv.actors)):
        raise ValueError("Only distinct development speakers can train the cue")
    _check_views(bank.views)
    keys = [row.key for row in inv.probes]
    if len(keys) != len(bank.views) or len(set(keys)) != len(keys):
        raise ValueError("Each training utterance needs one feature vector")
    pairs = sorted({(a, s) for a, s, _ in keys})
    actors = sorted({a for a, _ in pairs})
    if len(actors) < FOLDS or not set(actors).issubset(inv.actors):
        raise ValueError("Need at least five registered speakers")
    order = [(a, s, v) for a, s in pairs for v in VOICES]
    if set(order) != set(keys) or any(s not in TRAIN_SCRIPTS for _, s in pairs):
        raise ValueError("Expected complete same-script development pairs")
    index = {key: i for i, key in enumerate(keys)}
    folds = {actor: i % FOLDS for i, actor in enumerate(actors)}
    return bank.views[[index[k] for k in order]], np.array(
        [folds[a] for a, _, _ in order]
    )


def _ridge(x, y):
    center = x.mean(axis=0)
    normalizer = np.sqrt(x.shape[1])
    z = (x - center) / normalizer
    design = np.vstack(((z[1::2] + z[::2]) / np.sqrt(2), z[1::2] - z[::2]))
    response = np.r_[(y[1::2] + y[::2]) / np.sqrt(2), y[1::2] - y[::2]]
    if design.shape[0] < design.shape[1]:
        gram = design @ design.T
        gram.flat[:: len(gram) + 1] += RIDGE
        weight = design.T @ np.linalg.solve(gram, response)
    else:
        gram = design.T @ design
        gram.flat[:: len(gram) + 1] += RIDGE
        weight = np.linalg.solve(gram, design.T @ response)
    return center, weight / normalizer


def _score(x, center, weight):
    return np.einsum("ij,j->i", x - center, weight)


def _crossfit(x, y, folds):
    scores = np.empty(len(x), np.float64)
    for fold in range(FOLDS):
        held = folds == fold
        scores[held] = _score(x[held], *_ridge(x[~held], y[~held]))
    return scores


def _temperature(scores, y):
    margins = scores * y

    def slope(value):
        return np.sum(margins * np.exp(-np.logaddexp(0.0, value * margins)))

    if slope(0) <= 0:
        return 0.0
    if slope(LIMIT) >= 0:
        return LIMIT
    low, high = 0.0, LIMIT
    for _ in range(48):
        mid = (low + high) / 2
        if slope(mid) > 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def fit(bank):
    x, folds = _training(bank)
    target = np.tile([-1.0, 1.0], len(x) // 2)
    signs = np.random.default_rng(SEED).choice([-1.0, 1.0], len(x) // 2)
    result = {}
    for arm, layers in ARMS.items():
        rows = x[:, :layers].reshape(len(x), -1).astype(np.float64)
        y = target * signs.repeat(2) if arm == "shuffled" else target
        scale = _temperature(_crossfit(rows, y, folds), y)
        center, weight = _ridge(rows, y)
        result[arm + "_center"] = center
        result[arm + "_weight"] = weight
        result[arm + "_scale"] = np.array([scale], np.float64)
    validate(result)
    return result


def validate(state):
    shapes = {
        arm + "_" + name: (1 if name == "scale" else layers * WIDTH,)
        for arm, layers in ARMS.items()
        for name in ("center", "weight", "scale")
    }
    if not isinstance(state, dict) or set(state) != set(shapes):
        raise ValueError("Wrong cue state keys")
    for key, shape in shapes.items():
        value = state[key]
        if (
            not isinstance(value, np.ndarray)
            or value.shape != shape
            or value.dtype != np.float64
            or not np.isfinite(value).all()
            or (key.endswith("_scale") and not 0 <= value[0] <= LIMIT)
        ):
            raise ValueError("Invalid cue parameter " + key)


def predict(state, x):
    validate(state)
    _check_views(x)
    result = {}
    for arm, layers in ARMS.items():
        rows = x[:, :layers].reshape(len(x), -1)
        with np.errstate(over="raise", invalid="raise"):
            scores = _score(rows, state[arm + "_center"], state[arm + "_weight"])
            logits = scores * state[arm + "_scale"]
            result[arm] = np.exp(-np.logaddexp(0.0, -logits)).astype(np.float32)
    return result
