from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts import v6_contrast_choice as base
from scripts import v6_local_choice as local
from scripts.v6_local_choice_rows import reader as reader


GATES = ("matched", "shuffled_gate", "priority_only", "no_priority")
CHANNELS = 11
WIDTH = 2 * CHANNELS
SUBSETS = {
    "matched": tuple(range(WIDTH)),
    "shuffled_gate": tuple(range(WIDTH)),
    "priority_only": tuple(j for j in range(WIDTH) if j % CHANNELS < 4),
    "no_priority": tuple(j for j in range(WIDTH) if 4 <= j % CHANNELS < 9),
}


@dataclass(frozen=True)
class State:
    base: dict[str, np.ndarray]
    weights: np.ndarray


@dataclass(frozen=True)
class Decision:
    index: int | None
    logits: np.ndarray
    base_index: int | None
    update_index: int | None
    scores: np.ndarray


def validate(state):
    if not isinstance(state, State):
        raise ValueError("Expected a frozen sentence reader and learned update gate")
    base.validate(state.base)
    weights = state.weights
    if (
        type(weights) is not np.ndarray or weights.shape != (WIDTH + 1, len(GATES))
        or weights.dtype != np.float64 or not np.isfinite(weights).all()
        or any(weights[[j for j in range(WIDTH) if j not in SUBSETS[k]], i].any() for i, k in enumerate(GATES))
    ):
        raise ValueError("Invalid update weights or ablation columns")


def _features(primary, sentence, sentences, scores, mask_peak, mask_parallel):
    action, cue, priority = np.stack([scores[word] for word in sentence]).T
    positive = np.maximum(priority, 0)
    if mask_peak:
        positive[positive.argmax()] = 0
    high = np.linalg.norm(positive)
    low = np.linalg.norm(np.minimum(priority, 0))
    fraction = high / (high + low + 0.1)
    route, shared, _ = local._local(action, cue)
    strength = abs(shared @ primary["shared"][:, 0])
    parallel = 0.0 if mask_parallel else local._parallel(sentence, sentences)
    return (
        high, low, positive.max(), fraction, np.abs(action).max(), strength,
        np.linalg.norm(cue), route @ primary["route"][:, 0], parallel,
        fraction * strength, fraction * (1 - parallel),
    )


def signals(primary, sentences, scores, *, mask_peak=False, mask_parallel=False):
    absolute = np.asarray([
        _features(primary, s, sentences, scores, mask_peak, mask_parallel) for s in sentences
    ], np.float64)
    if not len(sentences) or not np.isfinite(absolute).all():
        raise ValueError("Expected nonempty finite sentence features")
    peers = np.zeros_like(absolute)
    if len(absolute) > 1:
        second, first = np.partition(absolute, -2, axis=0)[-2:]
        peers = np.where(absolute == first, second, first)
    return np.column_stack((absolute, absolute - peers))


def encode(state, sentences, request, rows):
    x, _, scores = base.encode(state.base, sentences, request, rows)
    features = signals(state.base, sentences, scores)
    gates = features @ state.weights[:-1] + state.weights[-1]
    if not np.isfinite(gates).all():
        raise ValueError("Nonfinite overwrite margin")
    return x, gates


def winner(scores):
    index = base.select(scores)
    return index if index is not None and scores[index] > 0 else None


def decide(state, x, scores):
    original = base.select(sum(base.components(state.base, x)))
    update = winner(scores)
    selected = original if update is None else update
    logits = local._routed(x.evidence, state.base, selected, 0)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite action margins")
    return Decision(selected, logits, original, update, scores)


def resolve(state, messages, *, rows):
    validate(state)
    sentences, request = local.parse(messages)
    if not sentences or not request:
        return Decision(None, np.zeros(2), None, None, np.zeros(len(sentences)))
    x, gates = encode(state, sentences, request, rows)
    return decide(state, x, gates[:, 0])


def endpoints(state, messages, *, rows):
    return resolve(state, messages, rows=rows).logits


def predict(state, messages, p_sad, *, rows):
    if (
        isinstance(p_sad, (bool, np.bool_)) or not isinstance(p_sad, (int, float, np.integer, np.floating))
        or not 0 <= p_sad <= 1
    ):
        raise ValueError("Expected a finite probability")
    left, right = endpoints(state, messages, rows=rows)
    p = float(p_sad)
    with np.errstate(over="raise", invalid="raise"):
        return np.float32((1 - p) * left + p * right)
