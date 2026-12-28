from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from scripts.reasoning_first_data import HZ

L2 = 4.0
WIDTH = 16


def _words(tokens, prefix, sequence):
    words = sequence.split()
    if not words:
        tokens[prefix + "empty"] = 1
        return
    tokens[prefix + "first " + words[0]] = 1
    tokens[prefix + "last " + words[-1]] = 1
    tokens[prefix + "n " + str(len(words))] = 1
    for word in words:
        tokens[prefix + "word " + word] = 1
    for a, b in zip(words, words[1:]):
        tokens[prefix + "two " + a + " " + b] = 1


def lexical(text, role, samples):
    log_s = math.log(samples / HZ)
    terms = {"bias": 1, "log_s": log_s, "log_s2": log_s**2, "ticks " + str(samples // 1600): 1,
             "role " + role: 1, "surface " + text: 1, "role_surface " + role + " " + text: 1}
    _words(terms, "now ", text)
    return terms


def past(prior, text):
    terms = {}
    for channel in ("self", "partner"):
        item = prior[channel]
        prefix = channel + " "
        _words(terms, prefix, item["text"])
        for key in ("gap", "silence", "span"):
            terms[prefix + key + " " + str(item[key].bit_length())] = 1
        for i, value in enumerate(item["occupancy"]):
            terms[prefix + f"activity {i}"] = value / 8
        if item["text"]:
            terms[prefix + "repeat"] = int(item["text"] == text)
            terms[prefix + "shared"] = len(set(text.split()).intersection(item["text"].split()))
    return terms


def acoustics(frames):
    if frames.ndim != 2 or frames.shape[1] != 42 or len(frames) == 0 or len(frames) % 4:
        raise ValueError("Expected complete ticks")
    x = frames[:, (32, 33, 34, 35, 36, 39)].astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Invalid contour")
    return np.concatenate((x.mean(0), x.std(0), x[:4].mean(0), x[-4:].mean(0)))


def softmax(logits):
    x = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


def loss(logits, labels):
    centered = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(centered)
    totals = p.sum(1)
    index = np.arange(len(labels)), labels
    nll = np.log(totals).sum() - centered[index].sum()
    p /= totals[:, None]
    p[index] -= 1
    return nll, p


def linear_objective(params, x, labels):
    weights = params.reshape(-1, 3)
    value, error = loss(x @ weights, labels)
    gradient = x.T @ error
    gradient[1:] += L2 * weights[1:]
    return value + 0.5 * L2 * np.square(weights[1:]).sum(), gradient.ravel()


def calibrate(delta, labels, base=None):
    if base is None:
        base = np.zeros_like(delta)
    if not np.isfinite(delta).all() or not np.isfinite(base).all() or not len(labels):
        raise ValueError("Missing calibration evidence")

    def derivative(scale):
        return np.sum(delta * loss(base + scale * delta, labels)[1])

    if derivative(0) >= 0:
        return 0.0
    low, high = 0.0, 1.0
    while derivative(high) < 0:
        high *= 2
        if not math.isfinite(high):
            raise ValueError("Unbounded calibration gain")
    for _ in range(48):
        mid = (low + high) / 2
        if derivative(mid) > 0:
            high = mid
        else:
            low = mid
    return (low + high) / 2


class Slots:
    def __init__(self, ticks, lengths):
        n = np.asarray(lengths, dtype=np.int64)
        if n.ndim != 1 or not len(n) or np.any(n < 1) or n.sum() != len(ticks):
            raise ValueError("Incomplete tick spans")
        self.values = np.asarray(ticks, dtype=np.float64)
        if self.values.ndim != 2 or not np.isfinite(self.values).all():
            raise ValueError("Invalid ticks")
        self.owner = np.repeat(np.arange(len(n)), n)
        self.offsets = n.cumsum() - n
        index = np.arange(len(ticks)) - self.offsets[self.owner]
        self.time = 2 * (index + 0.5) / n[self.owner] - 1
        self.width = self.values.shape[1]

    def initial(self):
        params = np.zeros((self.width + 1) * 2 + self.width * 6)
        params[2 * self.width:2 * self.width + 2] = (-1, 1)
        return params

    def forward(self, params):
        k = 2 * (self.width + 1)
        query = params[:k].reshape(self.width + 1, 2)
        head = params[k:].reshape(2, self.width, 3)
        keys = self.values @ query[:-1] + self.time[:, None] * query[-1]
        weights = np.exp(keys - np.maximum.reduceat(keys, self.offsets, axis=0)[self.owner])
        weights /= np.add.reduceat(weights, self.offsets, axis=0)[self.owner]
        pooled = np.stack([np.add.reduceat(self.values * a[:, None], self.offsets, axis=0) for a in weights.T])
        return head, weights, pooled

    def logits(self, params):
        head, _, pooled = self.forward(params)
        return (pooled @ head).sum(0)

    def objective(self, params, base, labels):
        head, weights, pooled = self.forward(params)
        value, g = loss(base + (pooled @ head).sum(0), labels)
        dh = pooled.transpose(0, 2, 1) @ g
        dq = np.empty((self.width + 1, 2))
        for i in range(2):
            grad = g @ head[i].T
            raw = np.einsum("ij,ij->i", self.values, grad[self.owner])
            center = np.einsum("ij,ij->i", pooled[i], grad)
            error = weights[:, i] * (raw - center[self.owner])
            dq[:-1, i] = self.values.T @ error
            dq[-1, i] = self.time @ error
        derivative = np.r_[dq.ravel(), dh.ravel()] + L2 * params
        return value + 0.5 * L2 * (params @ params), derivative


@dataclass(frozen=True)
class Components:
    fixed: np.ndarray
    history: np.ndarray
    cheap: np.ndarray
    residual: np.ndarray

    def combine(self, arm, donor=None):
        if arm in ("cheap", "zero"):
            return self.fixed + self.history + self.cheap
        if arm == "full":
            return self.fixed + self.history + self.cheap + self.residual
        if donor is not None:
            if arm == "current_swap":
                return self.fixed + self.history + donor.cheap + donor.residual
            if arm == "slot_swap":
                return self.fixed + self.history + self.cheap + donor.residual
            if arm == "history_swap":
                return self.fixed + donor.history + self.cheap + self.residual
        raise ValueError("Missing donor or unknown arm")


@dataclass(frozen=True)
class Head:
    vocabulary: dict
    text: np.ndarray
    linear: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    center: np.ndarray
    axes: np.ndarray
    slots: np.ndarray
    gains: np.ndarray

    def score(self, features, weights):
        result = np.zeros(3)
        for key, value in features.items():
            if key in self.vocabulary:
                result += value * weights[self.vocabulary[key]]
        return result

    def text_logits(self, text, role, samples, prior):
        return self.gains[0] * self.score(lexical(text, role, samples) | past(prior, text), self.text)

    def components(self, text, role, samples, prior, frames, ticks=None):
        length = samples // 1600
        if len(frames) != length * 4 or (ticks is not None and ticks.shape != (length, 320)):
            raise ValueError("Mismatched speech and completed ticks")
        fixed = self.score(lexical(text, role, samples), self.linear)
        history = self.score(past(prior, text), self.linear)
        values = (acoustics(frames) - self.mean) / self.scale
        cheap = values @ self.linear[len(self.vocabulary):]
        residual = np.zeros(3)
        if ticks is not None:
            projected = (ticks - self.center) @ self.axes
            residual = Slots(projected, [length]).logits(self.slots)[0]
        gain = self.gains[1]
        return Components(fixed * gain, history * gain, cheap * gain, residual * self.gains[2])

    def pack(self):
        return {key: np.array(list(value)) if key == "vocabulary" else value for key, value in vars(self).items()}

    @classmethod
    def load(cls, source):
        with np.load(source, allow_pickle=False) as arrays:
            values = dict(arrays)
        vocab = values.pop("vocabulary").tolist()
        if len(vocab) != len(set(vocab)) or not all(np.isfinite(value).all() for value in values.values()):
            raise ValueError("Invalid policy parameters")
        return cls({key: i for i, key in enumerate(vocab)}, **values)


def solve(objective, initial, *args):
    from scipy.optimize import minimize

    result = minimize(objective, initial, args=args, jac=True, method="L-BFGS-B",
                      options={"maxiter": 200, "maxcor": 5})
    if result.status not in (0, 1) or not all(np.isfinite(v).all() for v in (result.fun, result.jac, result.x)):
        raise ValueError("Invalid optimization")
    return result.x, dict(iterations=int(result.nit), converged=bool(result.success),
                          loss=float(result.fun), gradient=float(np.max(np.abs(result.jac))))


def sparse_base(terms, cheap, labels):
    from scipy.sparse import csr_matrix, hstack

    counts = Counter(key for row in terms for key in row)
    keys = ["bias", *sorted(k for k, n in counts.items() if n >= 4 and k != "bias")]
    index = {k: i for i, k in enumerate(keys)}
    data, cols, bounds = [], [], [0]
    for row in terms:
        for key, value in row.items():
            if key in index:
                cols.append(index[key])
                data.append(value)
        bounds.append(len(cols))
    x = csr_matrix((data, cols, bounds), shape=(len(terms), len(keys)), dtype=float)
    x_full = hstack((x, csr_matrix(cheap)), format="csr")
    text, text_report = solve(linear_objective, np.zeros(len(keys) * 3), x, labels)
    full, full_report = solve(linear_objective, np.zeros(x_full.shape[1] * 3), x_full, labels)
    full = full.reshape(-1, 3)
    return index, text.reshape(-1, 3), full, x_full @ full, dict(text=text_report, cheap=full_report)
