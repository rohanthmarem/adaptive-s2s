import re

import numpy as np

SYMBOLS = "_abcdefghijklmnopqrstuvwxyz'|"
FRAMES = 4
STEP = .02
WINDOW = 15


def context(ticks):
    return np.minimum(np.arange(ticks)[:, None] + np.arange(3), ticks - 1)


def intervals(scores, tokens, duration):
    from .delivery_words import _ctc_path

    if (not 0 < duration <= WINDOW or not len(scores) <= duration / STEP + 1e-5
            or not len(tokens) or len(tokens) > len(scores)):
        return None
    if scores.shape != (len(scores), len(SYMBOLS)) or not np.isfinite(scores).all():
        raise ValueError("Expected a finite alphabet score per frame")
    labels, first, last = [], [], []
    for token in tokens:
        if len(token) > len(scores):
            return None
        word = token.strip().strip(".,!?;:\"()“”").replace("’", "'").lower()
        if not re.fullmatch("[a-z]+(?:'[a-z]+)*", word):
            return None
        if labels:
            labels.append(SYMBOLS.index("|"))
        first.append(2 * len(labels) + 1)
        labels.extend(SYMBOLS.index(c) for c in word)
        last.append(2 * len(labels) - 1)
        if len(labels) > len(scores):
            return None
    path = _ctc_path(scores, labels)
    if path is None:
        return None
    left = path.searchsorted(first) * STEP + .0025
    right = path.searchsorted(last, side="right") * STEP + .0025
    middle = (right[:-1] + left[1:]) / 2
    left = np.maximum(left - .06, np.r_[0., middle])
    right = np.minimum(right + .06, np.r_[middle, duration])
    return list(zip(left.tolist(), right.tolist(), strict=True))


class TickAlignment:
    def __init__(self, w1, b1, w2, b2, penalty):
        self.w1, self.b1, self.w2, self.b2 = (np.asarray(x, dtype=np.float32) for x in (w1, b1, w2, b2))
        self.penalty = float(penalty)
        if (self.w1.ndim != 2 or not self.w1.size or self.w1.shape[0] % 3 or self.b1.shape != (self.w1.shape[1],)
                or self.w2.shape != (self.b1.size, FRAMES * len(SYMBOLS)) or self.b2.shape != (self.w2.shape[1],)
                or not 0 <= self.penalty <= 2
                or not all(np.isfinite(x).all() for x in (self.w1, self.b1, self.w2, self.b2))):
            raise ValueError("Invalid frame projection")

    def emissions(self, hidden):
        h = np.asarray(hidden, np.float32)
        if h.ndim != 2 or not h.size or 3 * h.shape[1] != self.w1.shape[0] or not np.isfinite(h).all():
            raise ValueError("Incompatible streaming states")
        x = h[context(len(h))].reshape(len(h), -1)
        layer = np.maximum(x @ self.w1 + self.b1, 0.)
        scores = (layer @ self.w2 + self.b2).reshape(-1, len(SYMBOLS))
        scores[:, 0] -= self.penalty
        return scores

    def align(self, hidden, tokens, duration):
        if not 0 < duration <= WINDOW or not len(hidden):
            return None
        return intervals(self.emissions(hidden), tokens, duration)

    def save(self, path, graph):
        with path.open("wb") as f:
            np.savez(f, version=1, graph=graph, alphabet=SYMBOLS, penalty=self.penalty,
                     w1=self.w1.astype(np.float16), b1=self.b1, w2=self.w2.astype(np.float16), b2=self.b2)

    @classmethod
    def load(cls, path, graph):
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != 1 or str(data["graph"]) != graph or str(data["alphabet"]) != SYMBOLS:
                raise ValueError("Incompatible timing head and encoder")
            return cls(data["w1"], data["b1"], data["w2"], data["b2"], data["penalty"])
