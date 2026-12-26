from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Protocol

TONE_ACTION = {
    "angry": "validate",
    "disgusted": "validate",
    "fearful": "support",
    "happy": "warm",
    "neutral": "plain",
    "sad": "support",
    "calm": "plain",
    "surprised": "curious",
}
FEATURES = (*TONE_ACTION, "valence", "arousal")
V5_STRONG_HESITATION = 0.77596


class FinalSpan(Protocol):
    evidence: str
    affect_probs: Mapping[str, float]
    valence: float
    arousal: float
    ranking_active: bool
    hesitation_score: float


def acoustic_features(
    probabilities: Mapping[str, float], valence: float, arousal: float
) -> tuple[float, ...] | None:
    if probabilities.keys() != TONE_ACTION.keys():
        return None
    values = tuple(probabilities[name] for name in TONE_ACTION)
    if not all(0 <= v <= 1 for v in values) or abs(sum(values) - 1) > 0.001:
        return None
    if not (-1 <= valence <= 1 and -1 <= arousal <= 1):
        return None
    return (*values, valence, arousal)


def choose_delivery(
    features: Sequence[float],
    weights: Mapping[str, Sequence[float]],
    threshold: float,
) -> str:
    scores = {
        name: row[0] + sum(w * x for w, x in zip(row[1:], features, strict=True))
        for name, row in weights.items()
    }
    best = max(scores, key=scores.get)
    if best == "plain":
        return best
    confidence = 1 / sum(math.exp(score - scores[best]) for score in scores.values())
    return best if confidence >= threshold else "plain"


def span_delivery(span: FinalSpan) -> str:
    from .policy_weights import ACTION_WEIGHTS, MIN_SCORE

    if span.evidence != "good":
        return "plain"
    features = acoustic_features(span.affect_probs, span.valence, span.arousal)
    if features is None:
        return "plain"
    return choose_delivery(features, ACTION_WEIGHTS, MIN_SCORE)
