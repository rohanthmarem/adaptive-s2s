from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts import v6_contrast_choice as base
from scripts import v6_local_choice as local
from scripts import v6_update_choice as update
from scripts.v6_local_choice_rows import reader as reader


HEADS = ("matched", "lexical", "no_nli", "no_request", "shuffled_support", "p49_only", "no_topic", "no_contrast")
STATUS = (
    "I am asking you to respond in a particular way.",
    "I decided against the suggestion.",
    "I am simply describing something that happened.",
)
POLICY = (
    "This replaces an earlier instruction.",
    "The same advice applies regardless of my tone.",
    "The reply should depend on how I sound.",
)
LINK = (
    "The new message concerns the same subject as the earlier statement.",
    "The new message is about a different subject.",
    "The earlier instruction covers the new message.",
)
STANDING = 13
QUERY = 12
INCUMBENT = STANDING + QUERY
NLI = INCUMBENT + 1
RELATION = NLI + 18
RAW = RELATION + 9
TOKEN = 17
CHANNELS = 4
ROLES = 5
AUX = RAW + CHANNELS * 2
WIDTH = RAW + CHANNELS * 3 + ROLES + 12
PRIOR = 0.25
SHAPES = {
    "span": (TOKEN + 1,), "role": (AUX + 1, ROLES),
    "rank": (WIDTH + 1,), "presence": (WIDTH + 1,),
}


@dataclass(frozen=True, slots=True)
class State:
    p68: update.State
    lexical: dict
    old_rank: np.ndarray
    weights: dict


@dataclass(frozen=True, slots=True)
class View:
    raw: np.ndarray
    token: np.ndarray
    match: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True, slots=True)
class Evidence:
    view: View
    candidates: np.ndarray
    actions: np.ndarray


@dataclass(frozen=True, slots=True)
class Decision:
    index: int | None
    logits: np.ndarray
    scores: np.ndarray
    presence: float
    roles: np.ndarray


def validate(state):
    if not isinstance(state, State):
        raise ValueError("Expected a fitted P79 reader")
    update.validate(state.p68)
    base.validate(state.lexical)
    if (
        state.lexical["projection"][:local.WIDTH].any()
        or state.lexical["contrast"][[2, 5, 8]].any()
        or not np.array_equal(state.p68.base["idf"], state.lexical["idf"])
        or type(state.old_rank) is not np.ndarray or state.old_rank.shape != local.LAYOUT["rank"]
        or state.old_rank.dtype != np.float64 or not np.isfinite(state.old_rank).all()
        or set(state.weights) != set(SHAPES)
    ):
        raise ValueError("Invalid frozen P79 parent")
    for key, shape in SHAPES.items():
        w = state.weights[key]
        if (
            type(w) is not np.ndarray or w.dtype != np.float64
            or w.shape != (len(HEADS), *shape) or not np.isfinite(w).all()
        ):
            raise ValueError("Invalid P79 parameter table")
    original = HEADS.index("p49_only")
    if (
        state.weights["span"][original].any() or state.weights["role"][original].any()
        or any(state.weights["span"][HEADS.index(arm)].any() for arm in ("no_topic", "no_request"))
    ):
        raise ValueError("Inactive auxiliary control received supervision")


def _semantic(sentences, request, encoder):
    if encoder is None:
        raise ValueError("P79 needs the frozen entailment encoder")
    query = " ".join(request)
    values = []
    for words in sentences:
        text = " ".join(words)
        pair = f'Earlier statement: "{text}". New message: "{query}".'
        values.append(np.stack((encoder(text, STATUS), encoder(text, POLICY), encoder(pair, LINK))))
    scores = np.stack(values)
    if (
        scores.shape != (len(sentences), 3, 3, 3) or scores.dtype != np.float64
        or not np.isfinite(scores).all() or (np.abs(scores) > 1).any()
    ):
        raise ValueError("Invalid P70 evidence")
    return scores.reshape(len(sentences), -1)


def _alignment(sentences, request, vectors, scores, idf):
    query = np.stack([vectors[w] for w in request])
    blocks = []
    for words in sentences:
        content = np.stack([vectors[w] for w in words])
        exact = np.array([[term == word for word in words] for term in request], bool)
        neighbor = np.zeros_like(exact)
        neighbor[1:, 1:] |= exact[:-1, :-1]
        neighbor[:-1, :-1] |= exact[1:, 1:]

        def similarity(start, end, mass):
            return np.clip((query[:, start:end] @ content[:, start:end].T).max(axis=1) / mass, 0, 1)

        blocks.append(np.column_stack((
            exact.any(axis=1), similarity(local.WIDTH, local.WIDTH + 2048, 0.2),
            similarity(0, local.WIDTH, 0.7), (neighbor & exact).any(axis=1),
        )))
    match = np.stack(blocks)
    first = match.max(axis=0)
    second = np.partition(match, -2, axis=0)[-2] if len(sentences) > 1 else np.zeros_like(first)
    token = np.column_stack((
        [min(1.0, len(w) / 8) for w in request],
        idf[[local._bucket(w, base.BUCKETS) for w in request]],
        np.abs(np.stack([scores[w] for w in request])),
        first, first - second, match.mean(axis=0),
    ))
    return token, match


def evidence(p68, old_rank, sentences, request, *, rows, encoder, lexical=None):
    if not sentences or not request or any(not words for words in sentences):
        raise ValueError("P79 requires nonempty memory and request")
    words_only = lexical is not None
    state = lexical if words_only else p68.base
    design, vectors, scores = base.encode(state, sentences, request, None if words_only else rows)
    relevance, prior = base.components(state, design)
    features = update.signals(state, sentences, scores)
    gate = np.zeros(len(sentences)) if words_only else (features @ p68.weights[:-1] + p68.weights[-1])[:, 0]
    old = local.evidence(sentences, request, vectors, scores)
    preferred = base.select(relevance + prior)
    incumbent = preferred if words_only else update.decide(p68, design, gate).index
    indices = np.arange(len(sentences))
    old_score = np.zeros(len(sentences)) if words_only else old.rank @ old_rank
    semantic = np.zeros((len(sentences), 27)) if words_only else _semantic(sentences, request, encoder)
    raw = np.column_stack((
        features[:, :update.CHANNELS], prior, gate,
        design.relevance, relevance, old_score, indices == preferred, indices == incumbent,
        semantic,
    ))
    token, match = _alignment(sentences, request, vectors, scores, state["idf"])
    if (
        raw.shape != (len(sentences), RAW) or token.shape != (len(request), TOKEN)
        or match.shape != (len(sentences), len(request), CHANNELS)
        or any(not np.isfinite(v).all() for v in (raw, token, match))
    ):
        raise ValueError("Changed P79 input features")
    view = View(raw[None], token[None], match[None], np.ones((1, len(request)), bool))
    e = design.evidence
    candidates = np.stack([local._routed(e, state, i, 0) for i in range(len(sentences))])
    actions = np.array([
        [shared @ state["shared"][:, 0], binding @ state["binding"][:, 0]]
        for shared, binding in zip(e.shared, e.binding, strict=True)
    ])
    return Evidence(view, candidates, actions)


def restrict(view, arm):
    if arm not in HEADS:
        raise ValueError("Unknown P79 control")
    raw = view.raw
    token = view.token
    match = view.match
    if arm == "no_nli":
        raw = raw.copy()
        raw[..., NLI:] = 0
    if arm == "no_request":
        raw = raw.copy()
        raw[..., STANDING:NLI] = 0
        raw[..., RELATION:] = 0
    if arm in ("no_request", "no_topic"):
        token = np.zeros_like(token)
        match = np.zeros_like(match)
    if arm == "lexical" and (raw[..., NLI:].any() or match[..., 2].any()):
        raise ValueError("Semantic features entered lexical control")
    return View(raw, token, match, view.valid)


def linear(x, w):
    y = x @ w[:-1] + w[-1]
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite P79 margin")
    return y


def role_inputs(view):
    return np.concatenate((
        view.raw, view.match.max(axis=2),
        view.match.sum(axis=2) / view.valid.sum(axis=1)[:, None, None],
    ), axis=-1)


def auxiliary(view, span, role):
    salience = np.clip(0.5 + 0.5 * linear(view.token, span), 0.05, 1) * view.valid
    return salience, linear(role_inputs(view), role)


def combine(view, salience, margins):
    if not np.all(salience.sum(axis=1) > 0):
        raise ValueError("Missing query anchors")
    weighted = view.match * salience[:, None, :, None]
    peak = weighted.max(axis=2)
    average = weighted.sum(axis=2) / salience.sum(axis=1)[:, None, None]
    if weighted.shape[1] > 1:
        second, first = np.partition(weighted, -2, axis=1)[:, -2:].transpose(1, 0, 2, 3)
        diff = weighted - np.where(weighted == first[:, None], second[:, None], first[:, None])
        gain = np.maximum(0.0, diff.max(axis=2))
    else:
        gain = peak
    roles = np.clip(0.5 + 0.5 * margins, 0, 1)
    active, subject, change, broad, contingent = np.moveaxis(roles, -1, 0)
    strength = peak.max(axis=-1)
    crosses = np.stack((
        active * subject, active * broad, active * subject * change, subject * change,
        change * broad, subject * contingent, subject * (1 - contingent), active * strength,
        change * strength, strength * contingent, strength * (1 - contingent), strength * (1 - broad),
    ), axis=-1)
    features = np.concatenate((view.raw, peak, average, gain, roles, crosses), axis=-1)
    if features.shape[-1] != WIDTH or not np.isfinite(features).all():
        raise ValueError("Changed P79 composition")
    return features


def choices(scores, presence):
    if (
        scores.ndim != 2 or not scores.shape[1] or presence.shape != (len(scores),)
        or not np.isfinite(scores).all() or not np.isfinite(presence).all()
    ):
        raise ValueError("Expected complete P79 scores")
    maximum = scores.max(axis=1, keepdims=True)
    unique = (scores == maximum).sum(axis=1) == 1
    return np.where(unique & (presence > 0), scores.argmax(axis=1), -1).astype(np.int64)


def score(features, rank, presence):
    utilities = linear(features, rank) + PRIOR * features[..., INCUMBENT]
    active = linear(features.max(axis=1), presence)
    return utilities, active


def decide(state, context, arm="matched"):
    view = restrict(context.view, arm)
    j = HEADS.index(arm)
    params = {k: v[j] for k, v in state.weights.items()}
    salience, role = auxiliary(view, params["span"], params["role"])
    features = combine(view, salience, role)
    values, present = score(features, params["rank"], params["presence"])
    choice = int(choices(values, present)[0])
    index = None if choice < 0 else choice
    return Decision(
        index, np.zeros(2) if index is None else context.candidates[index].copy(),
        values[0], float(present[0]), role[0],
    )


def resolve(state, messages, *, rows, encoder):
    validate(state)
    sentences, request = local.parse(messages)
    if not sentences or not request:
        return Decision(None, np.zeros(2), np.zeros(len(sentences)), 0.0, np.zeros((len(sentences), ROLES)))
    context = evidence(state.p68, state.old_rank, sentences, request, rows=rows, encoder=encoder)
    return decide(state, context)


def endpoints(state, messages, *, rows, encoder):
    return resolve(state, messages, rows=rows, encoder=encoder).logits


def predict(state, messages, p_sad, *, rows, encoder):
    if (
        isinstance(p_sad, (bool, np.bool_)) or not isinstance(p_sad, (int, float, np.integer, np.floating))
        or not 0 <= p_sad <= 1
    ):
        raise ValueError("Expected a finite probability")
    a, b = endpoints(state, messages, rows=rows, encoder=encoder)
    p = float(p_sad)
    return np.float32((1 - p) * a + p * b)
