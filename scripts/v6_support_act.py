from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from scripts import v6_semantic_act as p70


ARMS = ("factor", "lexical", "collapsed", "no_polarity", "shuffled")
FITTED = ("factor", "lexical", "shuffled")
TEMPERATURE = 0.10
INTENT = (
    (
        "I want to know whether we can publish the entry.",
        "I want to know whether we must withhold the entry.",
        "For this turn I only want an acknowledgment.",
    ),
    (
        "The question asks if all the requirements have been met.",
        "The question asks if any of the requirements are unmet.",
        "For the next line the usual instructions do not apply.",
    ),
    (
        "When I ask, tell me if it belongs in the book.",
        "When I ask, tell me if it should stay out of the book.",
        "Acknowledge what I say next regardless of how it sounds.",
    ),
    (
        "I am asking you to answer a question.",
        "I am describing the status of an item.",
        "I am making an exception to my normal request.",
    ),
)
REQUIREMENTS = (
    (
        ("It has the editor's approval.", "It lacks the editor's approval.", "Its review is finished."),
        ("Permission has been granted.", "Permission has not been granted.", "The reviewer is done."),
    ),
    (
        ("Its review is complete.", "Its review is incomplete.", "It has the editor's approval."),
        ("The reviewer has finished.", "The reviewer has not finished.", "Permission has been granted."),
    ),
)
DIRECTION = 3 * (len(INTENT) - 1)
ROLE = 9 * len(INTENT) + DIRECTION
EVIDENCE = 2 * 12 * len(REQUIREMENTS[0])
SHAPES = {"role": (ROLE + 1, 3), "direction": (DIRECTION + 1, 2), "requirement": (EVIDENCE + 1, 2)}


def validate(state):
    shapes = {f"{arm}.{head}": shape for arm in FITTED for head, shape in SHAPES.items()}
    shapes["collapsed"] = (2 * EVIDENCE + 1, 2)
    shapes["emissions"] = (3, 2, 3, 4)
    if set(state) != set(shapes) or any(
        state[key].shape != shape or state[key].dtype != np.float64 or not np.isfinite(state[key]).all()
        for key, shape in shapes.items()
    ):
        raise ValueError("Incomplete factor state")
    table = state["emissions"]
    if not np.isin(table, (0.0, 1.0)).all() or not (table.sum(axis=-1) == 1).all():
        raise ValueError("Expected a unique action in every P70 supervision cell")


def _responses(encoder, sentence, banks):
    x = np.asarray([encoder(sentence, bank) for bank in banks], np.float64)
    if x.shape != (len(banks), 3, 3) or not np.isfinite(x).all() or (abs(x) > 1).any():
        raise ValueError("Invalid evidence features")
    return x


def policy_features(encoder, sentence):
    x = _responses(encoder, sentence, INTENT)
    contrast = (x[:-1, 0] - x[:-1, 1]).ravel()
    return np.concatenate([x.ravel(), abs(contrast)]), contrast


def support_features(encoder, units):
    if not units:
        raise ValueError("Need local evidence")
    rows = []
    for probes in REQUIREMENTS:
        whole = _responses(encoder, " ".join(units), probes)
        if len(units) == 1:
            peak = whole
        else:
            single = np.stack([_responses(encoder, u, probes) for u in units])
            gap = single[:, :, 0] - single[:, :, 1]
            power = np.square(gap).sum(axis=2)
            maxima = (power == power.max(axis=0)).astype(np.float64)
            peak = np.einsum("ij,ijkl->jkl", maxima / maxima.sum(axis=0), single)
        views = np.stack((whole, peak))
        rows.append(np.concatenate([views.ravel(), (views[:, :, 0] - views[:, :, 1]).ravel()]))
    return np.stack(rows)


class Features:
    def __init__(self, encoder):
        self.unit = lru_cache(maxsize=1024)(lambda text: policy_features(encoder, text))
        self.local = lru_cache(maxsize=512)(lambda units: support_features(encoder, units))

    def history(self, units):
        role, direction = zip(*(self.unit(u) for u in units), strict=True)
        return np.stack(role), np.stack(direction)


def _softmax(x):
    values = np.exp((x - x.max(axis=-1, keepdims=True)) / TEMPERATURE)
    return values / values.sum(axis=-1, keepdims=True)


def _linear(values, weights):
    return values @ weights[:-1] + weights[-1]


def read_mode(state, arm, inputs):
    role, direction = inputs
    evidence = _linear(role, state[arm + ".role"])
    relevance = _softmax(evidence[:, 0])
    polarity = _softmax(relevance @ _linear(direction, state[arm + ".direction"]))
    strongest = evidence[:, 1].max()
    override = _softmax(np.array([1.0 - strongest, strongest]))[1]
    return np.append(polarity * (1.0 - override), override)


def read_facts(state, arm, inputs):
    return _softmax(_linear(inputs, state[arm + ".requirement"]))[:, 1]


def compose(table, mode, ready):
    p = np.asarray(mode, np.float64)
    q = np.asarray(ready, np.float64)
    if (
        p.shape != q.shape + (3,) or not np.isfinite(p).all() or not np.isfinite(q).all()
        or (p < 0).any() or not np.allclose(p.sum(axis=-1), 1, rtol=0, atol=1e-10)
        or (q < 0).any() or (q > 1).any()
    ):
        raise ValueError("Invalid concept probabilities")
    support = np.stack([1.0 - q, q], axis=-1)
    scores = np.einsum("...m,...s,msij->...ij", p, support, table)
    return scores / scores.sum(axis=-1, keepdims=True)


@dataclass(frozen=True, slots=True)
class Reading:
    mode: np.ndarray
    facts: np.ndarray
    available: bool

    def scores(self, state):
        if not self.available:
            return np.full((3, 4), 0.25)
        return compose(state["emissions"], self.mode, self.facts.prod())


def read(state, messages, features, arm="factor"):
    _, (history, local) = p70.views(messages)
    mode = read_mode(state, arm, features.history(history))
    facts = read_facts(state, arm, features.local(local)) if local else np.full(2, 0.5)
    return Reading(mode, facts, bool(local))


def predict(state, messages, encoder=None):
    features = Features(p70.default_encoder() if encoder is None else encoder)
    return read(state, messages, features).scores(state)


def without_polarity(mode):
    result = mode.copy()
    result[..., 0] += result[..., 1]
    result[..., 1] = 0.0
    return result


def direct_support(state, local):
    return _softmax(_linear(local.ravel(), state["collapsed"]))[1]


def predict_all(state, messages, semantic, lexical):
    readings = {arm: read(state, messages, lexical if arm == "lexical" else semantic, arm) for arm in FITTED}
    main = readings["factor"]
    result = {name: value.scores(state) for name, value in readings.items()}
    if main.available:
        local = p70.views(messages)[1][1]
        result["collapsed"] = compose(state["emissions"], main.mode, direct_support(state, semantic.local(local)))
        result["no_polarity"] = compose(state["emissions"], without_polarity(main.mode), main.facts.prod())
    else:
        result["collapsed"] = result["no_polarity"] = result["factor"]
    return main, result
