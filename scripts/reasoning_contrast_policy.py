from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from scripts.reasoning_contrast_source import LEXICAL

MARGIN = math.log(4.0)


@dataclass(frozen=True, slots=True)
class Prompt:
    action: Literal["attribute", "whole", "repair"]
    words: tuple[str, ...]
    focus: int | None

    def render(self):
        phrase = " ".join(self.words)
        if self.action == "whole":
            return f"I heard “{phrase}”."
        if self.action == "attribute":
            return f"In “{phrase}”, are you contrasting “{self.words[self.focus]}”?"
        return f"Is “{self.words[self.focus]}” the part you want to change?"


def clean(words):
    return bool(words) and all(LEXICAL.fullmatch(w) for w in words)


def attribute(words, evidence, margin=MARGIN):
    if (
        len(words) < 2
        or not clean(words)
        or not math.isfinite(evidence)
        or not math.isfinite(margin)
        or margin < 0
    ):
        return None
    if evidence > margin:
        return Prompt("attribute", tuple(words), 0)
    if evidence < -margin:
        return Prompt("whole", tuple(words), None)
    return None


def choose_slot(words, logits, threshold=MARGIN, gap=MARGIN):
    if (
        not clean(words)
        or len(words) != len(logits)
        or len({x.casefold() for x in words}) != len(words)
    ):
        return None
    if not all(map(math.isfinite, [*logits, threshold, gap])) or gap < 0:
        return None
    order = sorted(range(len(words)), key=logits.__getitem__, reverse=True)
    best = order[0]
    if logits[best] <= threshold or (
        len(order) > 1 and logits[best] - logits[order[1]] <= gap
    ):
        return None
    return Prompt("repair", tuple(words), best)


@dataclass(frozen=True)
class Head:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    intercept: float

    def score(self, matrix):
        features = np.asarray(matrix, dtype=float)
        if (
            not features.ndim
            or features.shape[-1] != len(self.mean)
            or np.isinf(features).any()
        ):
            raise ValueError("Unexpected or infinite observation")
        return (
            np.clip(np.nan_to_num((features - self.mean) / self.scale, nan=0), -5, 5)
            @ self.weights
            + self.intercept
        )

    def export(self):
        return {
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "weights": self.weights.tolist(),
            "intercept": self.intercept,
        }

    @classmethod
    def read(cls, record):
        return cls(
            *(np.asarray(record[k]) for k in ("mean", "scale", "weights")),
            record["intercept"],
        )


def fit(matrix, labels, importance=None):
    x = np.asarray(matrix, dtype=float)
    y = np.asarray(labels, dtype=float)
    if x.ndim != 2 or x.shape[0] != len(y) or set(y) != {0.0, 1.0} or np.isinf(x).any():
        raise ValueError("Expected two classes and finite or missing features")
    mean = np.nansum(x, axis=0) / np.maximum(1, np.isfinite(x).sum(axis=0))
    centered = np.nan_to_num(x - mean, nan=0.0)
    scale = centered.std(axis=0)
    scale[scale < 1e-8] = 1
    x = np.column_stack([np.clip(centered / scale, -5, 5), np.ones(len(y))])
    mass = (
        np.ones_like(y)
        if importance is None
        else np.asarray(importance, dtype=float).copy()
    )
    if not np.all(np.isfinite(mass) & (mass > 0)):
        raise ValueError("Invalid example weights")
    for selected in (y == 0, y == 1):
        mass[selected] *= 0.5 / mass[selected].sum()
    penalty = 0.05 * np.eye(x.shape[1])
    penalty[-1, -1] = 0
    beta = np.zeros(x.shape[1])
    for _ in range(20):
        p = 1 / (1 + np.exp(-np.clip(x @ beta, -30, 30)))
        gradient = x.T @ ((p - y) * mass) + penalty @ beta
        if np.max(np.abs(gradient)) < 1e-10:
            break
        hess = (x.T * (mass * p * (1 - p))) @ x + penalty
        beta -= np.linalg.solve(hess, gradient)
    else:
        raise ArithmeticError("Readout failed to converge")
    return Head(mean, scale, beta[:-1], float(beta[-1]))


def lexical(token):
    normalized = token.casefold()
    return len(normalized), sum(char in "aeiou" for char in normalized)


def context_features(rows):
    text, duration, acoustic, missing = [], [], [], []
    for row in rows:
        first, *rest = row["phrase"]
        text.append((*lexical(first), *lexical("".join(rest)), len(rest)))
        duration.append([row["duration"]])
        acoustic.append([row["pitch"], row["intensity"]])
        missing.append([int(row["pitch"] is None)])
    return {
        "text": np.asarray(text),
        "duration": np.asarray(duration),
        "pitch_missing": np.asarray(missing),
        "intensity": np.asarray(acoustic, dtype=float)[:, 1:],
        "sound": np.asarray(acoustic, dtype=float),
        "joint": np.column_stack((np.asarray(acoustic, dtype=float), duration)),
    }


def tick_features(tick):
    x = np.asarray(tick, dtype=float)
    if x.ndim != 3 or x.shape[1:] != (4, 42) or not np.isfinite(x).all():
        raise ValueError("Expected four finite 20 ms frames per word")
    db = x[:, :, 32]
    pitch = x[:, :, 34]
    voiced = x[:, :, 36] > 0
    relative = np.where(voiced, pitch, 0)
    top = np.where(voiced, pitch, -np.inf).max(axis=1)
    top[~voiced.any(axis=1)] = 0
    stats = np.column_stack(
        (
            db.mean(axis=1),
            db.max(axis=1),
            top,
            relative.sum(axis=1) / np.maximum(1, voiced.sum(axis=1)),
            voiced.mean(axis=1),
            x[:, :, 37].mean(axis=1),
        )
    )
    return {"stats": stats, "ticks": x.reshape(len(x), -1)}


def word_features(tokens, duration, gap, tick):
    sound = tick_features(tick)
    duration = np.log(np.asarray(duration, dtype=float))[:, None]
    timing = np.column_stack([duration, np.log1p(np.asarray(gap, dtype=float))])
    return dict(
        text=np.asarray([lexical(token) for token in tokens]),
        duration=duration,
        timing=timing,
        **sound,
        joint=np.column_stack((timing, sound["stats"])),
    )


def fit_arms(features, y, importance=None):
    return {name: fit(x, y, importance) for name, x in features.items()}


def logits(heads, features):
    if set(heads) != set(features):
        raise ValueError("Feature set drift")
    return {name: head.score(features[name]) for name, head in heads.items()}
