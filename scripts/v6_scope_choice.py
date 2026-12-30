from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts import v6_contrast_choice as base
from scripts import v6_local_choice as local
from scripts import v6_update_choice as update
from scripts.v6_local_choice_rows import reader as reader


HEADS = ("matched", "lexical", "no_nli", "no_request", "shuffled_support", "p49_only")
SELECTORS = (*HEADS, "P68", "P61", "P58")
SCOPE = (
    "This is a new instruction that applies to the next reply regardless of subject.",
    "This instruction concerns a specific subject.",
    "The speaker is describing something, not giving a current instruction.",
)
APPLICABILITY = (
    'This instruction applies to the request "{}".',
    'The user changes the earlier instructions for "{}".',
    'This is about a different subject from "{}".',
)
STANDING = 12
PLAIN = STANDING + 14 + 12
BLOCK = PLAIN + 9 + 9 + 9 + 12 + 9
WIDTH = 2 * BLOCK
CHANNELS = np.arange(WIDTH) % BLOCK
MASKS = {
    "lexical": CHANNELS < PLAIN,
    "no_nli": CHANNELS < PLAIN,
    "no_request": (CHANNELS < STANDING) | ((CHANNELS >= PLAIN) & (CHANNELS < PLAIN + 9)),
}


@dataclass(frozen=True)
class State:
    base: dict[str, np.ndarray]
    lexical: dict[str, np.ndarray]
    weights: np.ndarray


@dataclass(frozen=True)
class Decision:
    index: int | None
    logits: np.ndarray
    base_index: int | None
    scores: np.ndarray


@dataclass(frozen=True)
class Representation:
    matrix: np.ndarray
    design: base.Design
    relevance: np.ndarray
    prior: np.ndarray
    priority: np.ndarray
    vectors: dict[str, np.ndarray]
    tokens: dict[str, np.ndarray]


def validate(state):
    if not isinstance(state, State):
        raise ValueError("Expected P76 reader")
    base.validate(state.base)
    base.validate(state.lexical)
    w = state.weights
    if (
        state.lexical["projection"][:local.WIDTH].any()
        or state.lexical["contrast"][[2, 5, 8]].any()
        or not np.array_equal(state.base["idf"], state.lexical["idf"])
        or type(w) is not np.ndarray or w.shape != (WIDTH + 1, len(HEADS))
        or w.dtype != np.float64 or not np.isfinite(w).all()
        or any(w[:-1, HEADS.index(name)][~mask].any() for name, mask in MASKS.items())
    ):
        raise ValueError("Invalid scope weights, lexical reader or ablation")


def _overlap(sentences, request):
    columns = []
    for n in (1, 2):
        def grams(words):
            return {words[i:i + n] for i in range(len(words) - n + 1)}

        query = sorted(grams(request))
        if not query:
            columns.extend([np.zeros(len(sentences))] * 2)
            continue
        memory = [grams(s) for s in sentences]
        hits = np.array([[term in tokens for term in query] for tokens in memory], np.float64)
        weights = np.array([sum(map(len, term)) for term in query], np.float64)
        weights /= weights.max()
        columns.append((hits * weights).max(axis=1))
        columns.append((hits * weights / np.maximum(hits.sum(axis=0), 1)).sum(axis=1) / weights.sum())
    return np.column_stack(columns)


def _semantic(sentences, request, encoder):
    if encoder is None:
        blank = np.zeros((len(sentences), 9))
        return blank, blank
    query = " ".join(request)
    bank = tuple(pattern.format(query) for pattern in APPLICABILITY)
    units = [" ".join(words) for words in sentences]

    def embed(hypotheses):
        values = np.stack([encoder(text, hypotheses) for text in units])
        if (
            values.shape != (len(units), 3, 3) or values.dtype != np.float64
            or not np.isfinite(values).all() or (np.abs(values) > 1).any()
        ):
            raise ValueError("Invalid NLI evidence")
        return values.reshape(len(units), 9)

    return embed(SCOPE), embed(bank)


def _cross(left, right):
    return (left[:, :, None] * right[:, None, :]).reshape(len(left), -1)


def _contrast(values):
    if len(values) == 1:
        return np.zeros_like(values)
    second, first = np.partition(values, -2, axis=0)[-2:]
    return values - np.where(values == first, second, first)


def represent(primary, sentences, request, *, rows, encoder):
    if not sentences or not request or any(not s for s in sentences):
        raise ValueError("Scope selection requires nonempty memory and request")
    design, vectors, tokens = base.encode(primary, sentences, request, rows)
    relevance, prior = base.components(primary, design)
    priority = update.signals(primary, sentences, tokens)
    standing = np.column_stack((priority[:, :update.CHANNELS], prior))
    overlap = _overlap(sentences, request)
    topical = np.column_stack((design.relevance, relevance, overlap))
    strength = np.column_stack((relevance, overlap[:, 0], overlap[:, 2]))
    salience = standing[:, [3, 5, 7, -1]]
    scope, applies = _semantic(sentences, request, encoder)
    role = scope[:, 1::3] - scope[:, ::3]
    link = applies[:, 1::3] - applies[:, ::3]
    values = np.column_stack((
        standing, topical, _cross(strength, salience),
        scope, applies, _cross(strength, role), _cross(link, salience), _cross(link, role),
    ))
    if values.shape != (len(sentences), BLOCK) or not np.isfinite(values).all():
        raise ValueError("Unexpected request and sentence features")
    matrix = np.column_stack((values, _contrast(values)))
    return Representation(matrix, design, relevance, prior, priority, vectors, tokens)


def margin(matrix, weights):
    scores = matrix @ weights[:-1] + weights[-1]
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite support margin")
    return scores


def decide(primary, item, scores):
    selected = update.winner(scores)
    logits = local._routed(item.design.evidence, primary, selected, 0)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite action margins")
    return Decision(selected, logits, base.select(item.relevance + item.prior), scores)


def resolve(state, messages, *, rows, encoder):
    validate(state)
    sentences, request = local.parse(messages)
    if not sentences or not request:
        return Decision(None, np.zeros(2), None, np.zeros(len(sentences)))
    if encoder is None:
        raise ValueError("Missing semantic encoder")
    item = represent(state.base, sentences, request, rows=rows, encoder=encoder)
    return decide(state.base, item, margin(item.matrix, state.weights[:, 0]))


def endpoints(state, messages, *, rows, encoder):
    return resolve(state, messages, rows=rows, encoder=encoder).logits


def predict(state, messages, p_sad, *, rows, encoder):
    if (
        isinstance(p_sad, (bool, np.bool_)) or not isinstance(p_sad, (int, float, np.integer, np.floating))
        or not 0 <= p_sad <= 1
    ):
        raise ValueError("Expected a finite probability")
    left, right = endpoints(state, messages, rows=rows, encoder=encoder)
    p = float(p_sad)
    with np.errstate(over="raise", invalid="raise"):
        return np.float32((1 - p) * left + p * right)
