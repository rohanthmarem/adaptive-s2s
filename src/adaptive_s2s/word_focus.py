import hashlib
import re

import numpy as np


LEXICAL = re.compile(r"[a-z]+(?:'[a-z]+)*")
FEATURES = 11


def overlaps(times, length, step):
    spans = np.array(times, dtype=np.float32).reshape(-1, 2)
    if (length < 0 or step <= 0 or not np.isfinite(spans).all()
            or (spans[:, 0] < 0).any() or (spans[:, 1] <= spans[:, 0]).any()):
        raise ValueError("Expected positive word intervals and tick size")
    t = np.arange(length, dtype=np.float32) * step
    weight = np.maximum(0., np.minimum(t + step, spans[:, 1:]) - np.maximum(t, spans[:, :1]))
    return weight / np.maximum(weight.sum(1, keepdims=True), 1e-8)


def relative(x):
    if not len(x):
        return x.copy()
    centered = x - x.mean(0)
    return centered / np.maximum(centered.std(0), .01)


def clocks(tokens, times):
    n = len(tokens)
    if len(times) != n:
        raise ValueError("Missing word spans")
    length = np.array([len(t) for t in tokens], dtype=np.float32)
    index = np.arange(n, dtype=np.float32)
    shape = np.column_stack([length, index / max(1, n - 1), index == 0, index == n - 1,
                             np.full(n, n, np.float32)])
    if not n:
        return dict(shape=shape, duration=np.zeros((0, 6), np.float32))
    start, end = np.array(times, dtype=np.float32).T
    duration = np.log(np.maximum(1, end - start))
    speed = duration - np.log(length.clip(1))
    gap = np.log1p(np.maximum(0, start[1:] - end[:-1]))
    return dict(shape=shape, duration=np.column_stack([duration, speed, relative(duration), relative(speed),
                                                      np.r_[0., gap], np.r_[gap, 0.]]).astype(np.float32))


def measurements(weights, x):
    mean = weights @ x
    square = weights @ np.square(x)
    deviation = np.sqrt(np.maximum(square - mean ** 2, 0.))
    peak = np.zeros_like(mean)
    for row, w in enumerate(weights):
        if w.any():
            peak[row] = x[w > 0].max(0)
    return np.column_stack([mean, relative(mean), deviation, relative(peak)])


def quantize_focus(scores):
    x = np.asarray(scores)
    if not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("Word emphasis scores must be between zero and one")
    return (1 + np.rint(254 * x)).astype(np.uint8)


def encoder_digest(folder):
    with (folder / "ticks.onnx").open("rb") as graph:
        return hashlib.file_digest(graph, "sha256").hexdigest()


def phrases(words, stop):
    indices, tokens, times = [], [], []
    for i, row in enumerate(words):
        word = "".join(LEXICAL.findall(row["text"].lower().replace("’", "'")))
        start, end = row["start"], row["end"]
        if not word or not 0 <= start < end or start >= stop:
            continue
        if times and (start - times[-1][1] >= .75 or end - times[0][0] > 8. or len(times) == 32):
            yield indices, tokens, times
            indices, tokens, times = [], [], []
        indices.append(i)
        tokens.append(word)
        times.append((start, end))
    if times:
        yield indices, tokens, times


class WordFocus:
    def __init__(self, width, weights, bias, lag):
        self.weights = np.asarray(weights, dtype=np.float32)
        self.bias = float(bias)
        self.width = int(width)
        self.lag = int(lag)
        if (self.width < 1 or self.weights.shape != (4 * self.width + FEATURES,)
                or not np.isfinite(self.weights).all() or not np.isfinite(self.bias) or self.lag not in (0, 1, 2)):
            raise ValueError("Invalid word emphasis projection")

    def save(self, path, encoder):
        with path.open("wb") as f:
            np.savez(f, width=self.width, weights=self.weights, bias=self.bias, lag=self.lag,
                     graph=encoder_digest(encoder), version=1)

    @classmethod
    def load(cls, path, encoder):
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != 1 or str(data["graph"]) != encoder_digest(encoder):
                raise ValueError("Wrong word emphasis head for this encoder")
            return cls(data["width"], data["weights"], data["bias"], data["lag"])

    def predict(self, tokens, times, visible):
        refs = clocks(tokens, times)
        geometry = overlaps(times, len(visible), 4)
        x = np.column_stack([refs["shape"], refs["duration"], measurements(geometry, visible)])
        scores = 1 / (1 + np.exp(-np.clip(x @ self.weights + self.bias, -50, 50)))
        return np.where(geometry.any(1), quantize_focus(scores), np.uint8(0))

    def attach(self, trace, hidden):
        h = np.asarray(hidden, np.float32)
        if (trace["delay_ms"] != self.lag * 80 or h.ndim != 2 or h.shape[1] != self.width
                or not np.isfinite(h).all() or len(h) != int(trace["audio_ms"] // 80)):
            raise ValueError("Expected word scores from the same tick grid")
        trace["focus"] = dict(kind="requested_emphasis", available_ms=trace["audio_ms"])
        visible = h[self.lag:]
        words = trace["words"]
        for word in words:
            word.pop("focus_id", None)
        for indices, tokens, spans in phrases(words, .08 * len(visible)):
            if len(indices) < 2:
                continue
            lo = max(0, int(min(a for a, _ in spans) / .08))
            hi = int(np.ceil(max(b for _, b in spans) / .08))
            times = [(max(0., a * 50 - 4 * lo), b * 50 - 4 * lo) for a, b in spans]
            scores = self.predict(tokens, times, visible[lo:hi])
            for i, score in zip(indices, scores, strict=True):
                if score:
                    words[i]["focus_id"] = int(score)
