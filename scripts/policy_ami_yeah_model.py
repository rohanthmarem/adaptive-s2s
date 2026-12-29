from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from scripts.policy_ami_yeah import ROLES, require
from scripts.policy_ami_yeah_features import CONTEXT, DURATION, NATIVE, POOL, SPEAKER

ARMS = ("constant", "duration", "speaker", "context", "pitch", "prosody", "acoustic_only", "combined")
CACHED = ("context_plus_matched_acoustic", "context_plus_matched_acoustic_plus_guided")
SHIFT = "shifted_labels"
BLANK = "zero_acoustic"
DONOR = "past_acoustic"
HEADS = (2, 3)
RIDGE = 0.005
STEPS = 256
GRID = tuple(t / 20 for t in range(12, 37))


def arms(clock):
    return (*ARMS, SHIFT, BLANK, DONOR, *(CACHED if clock == "offset" else ()))


def columns(arm):
    context = np.arange(CONTEXT)
    audio = CONTEXT + np.arange(POOL)
    if arm == "constant":
        return context[:0]
    if arm == "duration":
        return context[:DURATION]
    if arm == "speaker":
        return context[DURATION:DURATION + SPEAKER]
    if arm == "context":
        return context
    if arm in ("pitch", "prosody"):
        channels = slice(33, 38) if arm == "pitch" else slice(32, 42)
        return np.r_[context, audio.reshape(-1, NATIVE)[:, channels].ravel()]
    if arm == "acoustic_only":
        return audio
    if arm in ("combined", SHIFT):
        return np.r_[context, audio]
    require(arm in CACHED, "unknown arm")
    return np.r_[context, audio + POOL] if arm == CACHED[0] else np.r_[context, audio + POOL, audio + 2 * POOL]


def supported(table, arm):
    return table.matched if arm in CACHED else table.valid


def training_rows(table, arm, classes):
    require(all(item.role is not None for item in table.items), "references unavailable")
    labels = np.array([ROLES.index(item.role) if item.role in ROLES[:classes] else -1 for item in table.items])
    rows = np.flatnonzero(supported(table, arm) & (labels >= 0))
    require(len(rows) > 0, "no known references")
    return rows, labels[rows]


def rotate(items, rows, y):
    groups = defaultdict(list)
    for k, i in enumerate(rows):
        item = items[i]
        groups[item.team, item.speaker].append((item.key, k))
    shifted = y.copy()
    for pairs in groups.values():
        order = [i for _, i in sorted(pairs)]
        shifted[order] = y[order[1:] + order[:1]]
    return shifted


def balance(teams):
    _, inverse, counts = np.unique(teams, return_inverse=True, return_counts=True)
    return 1.0 / (len(counts) * counts[inverse])


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def loss(z, y, mass):
    p = softmax(z)[np.arange(len(y)), y]
    return float(-mass @ np.log(np.maximum(p, 1e-12)))


def optimize(x, y, mass, classes):
    require(set(y) == set(range(classes)) and np.allclose(mass.sum(), 1.0)
            and (mass > 0).all() and (x[:, 0] == 1).all(), "invalid training set")
    largest = np.linalg.eigvalsh(x.T @ (mass[:, None] * x))[-1]
    step = 1.0 / (0.5 * largest + RIDGE)
    w = np.zeros((x.shape[1], classes), dtype=np.float64)
    target = np.eye(classes)[y]
    accelerated = w.copy()
    for k in range(STEPS):
        delta = softmax(x @ accelerated) - target
        gradient = x.T @ (delta * mass[:, None])
        gradient[1:] += RIDGE * accelerated[1:]
        updated = accelerated - step * gradient
        accelerated = updated + (k / (k + 3)) * (updated - w)
        w = updated
    require(np.isfinite(w).all(), "nonfinite weights")
    return w, {"step": float(step), "final_lookahead_gradient": float(np.abs(gradient).max())}


def intervene(z, donor=None):
    result = z.copy()
    result[:, -POOL:] = 0
    if donor is not None:
        ok = donor >= 0
        require(np.all(donor[ok] < np.flatnonzero(ok)), "noncausal donor")
        result[ok, -POOL:] = z[donor[ok], -POOL:]
    return result


@dataclass(slots=True)
class Head:
    features: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    temperature: float = 1.0

    def design(self, values, rows):
        result = np.ones((len(rows), len(self.features) + 1), dtype=np.float64)
        x = result[:, 1:]
        x[:] = values[np.ix_(rows, self.features)]
        x -= self.mean
        x /= self.scale
        np.clip(x, -5, 5, out=x)
        return result

    def calibrate(self, z, labels, mass):
        losses = [loss(z / t, labels, mass) for t in GRID]
        self.temperature = GRID[int(np.argmin(losses))]
        return {"temperature": self.temperature, "uncalibrated_nll": losses[GRID.index(1.0)],
                "calibrated_nll": min(losses), "calibration_n": len(labels)}


def train(fit, calibration, arm, classes):
    rows, y = training_rows(fit, arm, classes)
    features = columns(arm)
    raw = fit.x[np.ix_(rows, features)]
    mean = raw.mean(axis=0, dtype=np.float64)
    scale = np.maximum(raw.std(axis=0, dtype=np.float64), 1e-6)
    del raw
    head = Head(features, mean, scale, np.empty((0, classes)))
    shifted = rotate(fit.items, rows, y) if arm == SHIFT else y
    mass = balance([fit.items[i].team for i in rows])
    head.weights, info = optimize(head.design(fit.x, rows), shifted, mass, classes)
    info.update(train_n=len(rows), shifted=int((shifted != y).sum()), features=len(features))
    rows, y = training_rows(calibration, arm, classes)
    z = head.design(calibration.x, rows) @ head.weights
    info.update(head.calibrate(z, y, balance([calibration.items[i].team for i in rows])))
    return head, info


def fit_all(fit, calibration):
    heads, diagnostics = {}, {}
    for arm in arms(fit.clock):
        if arm in (BLANK, DONOR):
            continue
        for classes in HEADS:
            heads[arm, classes], diagnostics[f"{arm}_{classes}"] = train(fit, calibration, arm, classes)
    return heads, diagnostics


def predict(table, heads):
    require(all(item.role is None for item in table.items), "target labels visible")
    outputs = {}
    all_rows = np.arange(len(table.items))
    for classes in HEADS:
        for arm in arms(table.clock):
            model = heads["combined" if arm in (BLANK, DONOR) else arm, classes]
            x = model.design(table.x, all_rows)
            if arm == BLANK:
                x = intervene(x)
            elif arm == DONOR:
                x = intervene(x, table.donor)
            logits = x @ model.weights
            require(np.isfinite(logits).all(), "nonfinite scores")
            mask = supported(table, arm)
            temperature = np.full(len(mask), model.temperature)
            if arm != "context" and not mask.all():
                baseline = heads["context", classes]
                missing = np.flatnonzero(~mask)
                fallback = baseline.design(table.x, missing) @ baseline.weights
                logits[missing] = fallback
                temperature[missing] = baseline.temperature
            outputs[arm, classes] = logits, temperature
    return outputs
