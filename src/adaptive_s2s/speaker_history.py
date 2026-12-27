from collections import deque

import numpy as np


def profile(logits, mass, *, conditional: bool, pseudocount=16.0) -> np.ndarray:
    scores = np.asarray(logits, dtype=np.float64)
    weights = np.asarray(mass, dtype=np.float64)
    if (
        scores.ndim != 2
        or scores.shape[1] != 8
        or weights.shape != (len(scores),)
        or not np.isfinite(scores).all()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not np.isfinite(weights.sum())
        or weights.sum() <= 0
        or not np.isfinite(pseudocount)
        or pseudocount <= 0
    ):
        raise ValueError("Expected eight logits and positive total development mass")
    weights = weights * (len(weights) / weights.sum())
    adjusted = scores - scores.mean(axis=1, keepdims=True)
    global_center = np.average(adjusted, axis=0, weights=weights)
    if not conditional:
        return np.tile(global_center, (8, 1))
    assignment = (scores.argmax(axis=1)[:, None] == np.arange(8)) * weights[:, None]
    return (assignment.T @ adjusted + pseudocount * global_center) / (
        assignment.sum(0)[:, None] + pseudocount
    )


def residual(logits: np.ndarray, centers: np.ndarray, clip: float) -> np.ndarray:
    scores = np.asarray(logits, dtype=np.float64)
    if scores.ndim < 1 or scores.shape[-1] != 8 or not np.isfinite(scores).all():
        raise ValueError("Expected finite speaker scores")
    centered = scores - scores.mean(axis=-1, keepdims=True)
    bias = np.clip(centered - centers[scores.argmax(axis=-1)], -clip, clip)
    return bias - bias.mean(axis=-1, keepdims=True)


class SpeakerHistory:
    def __init__(
        self, centers, *, strength: float, limit: int = 8, smoothing: float = 4.0, clip: float = 2.0
    ):
        self.centers = np.array(centers, dtype=np.float64, copy=True)
        if (
            self.centers.shape != (8, 8)
            or not np.isfinite(self.centers).all()
            or type(limit) is not int
            or limit < 1
            or not np.isfinite([strength, smoothing, clip]).all()
            or strength < 0
            or smoothing <= 0
            or clip <= 0
        ):
            raise ValueError("Invalid speaker profile or adaptation settings")
        self.smoothing = smoothing
        self.strength = strength
        self.clip = clip
        self._past = deque(maxlen=limit)

    def reset(self):
        self._past.clear()

    def step(self, logits: np.ndarray) -> np.ndarray:
        scores = np.array(logits, dtype=np.float64, copy=True)
        if scores.shape != (8,):
            raise ValueError("Pass one completed turn at a time")
        evidence = residual(scores, self.centers, self.clip)
        if self._past:
            scores -= (
                self.strength * np.sum(self._past, axis=0) / (self.smoothing + len(self._past))
            )
        self._past.append(evidence)
        return scores
