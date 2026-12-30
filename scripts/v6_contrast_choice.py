from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts import v6_local_choice as local
from scripts.v6_local_choice_rows import reader as reader


BUCKETS = 16384
INHERITED = {k: v for k, v in local.LAYOUT.items() if k != "rank"}
LEARNED = {"idf": (BUCKETS,), "contrast": (9,), "residual": (7,), "joint": (16,)}
LAYOUT = INHERITED | LEARNED
SELECTORS = ("matched", "joint_rank", "query_only", "no_request")


def validate(state):
    if set(state) != set(LAYOUT) or any(
        type(x) is not np.ndarray or x.shape != LAYOUT[key] or x.dtype != np.float64 or not np.isfinite(x).all()
        for key, x in state.items()
    ) or (state["idf"] <= 0).any() or (state["idf"] > 1).any():
        raise ValueError("Invalid contrast reader state")


def inherit(source):
    local.validate(source)
    return {key: source[key] for key in INHERITED}


def project(state, vocabulary, rows):
    if rows is None and state["projection"][:local.WIDTH].any():
        raise ValueError("Missing semantic rows")
    features = {word: local.vector(word, state["center"], rows) for word in vocabulary}
    scores = np.stack(list(features.values())) @ state["projection"]
    if not np.isfinite(scores).all():
        raise ValueError("Invalid token evidence")
    return features, dict(zip(features, scores, strict=True))


def _interaction(terms, query, request, sentence, importance):
    def similarity(section, scale):
        matches = query[:, section] @ terms[:, section].T
        return np.clip(matches.max(axis=1) / scale, 0, 1)

    hits = np.asarray([w in sentence for w in request], np.float64)
    channels = np.stack((
        hits, similarity(slice(local.WIDTH, local.WIDTH + 2048), 0.2),
        similarity(slice(local.WIDTH), 0.7),
    ))
    weighted = channels * importance
    return np.concatenate((
        weighted.max(axis=1), weighted.sum(axis=1) / importance.sum(),
        (weighted * channels).sum(axis=1) / importance.sum(),
    ))


def _prior(action, priority):
    a = np.abs(action).max()
    positive = np.maximum(priority, 0)
    peak, mass = positive.max(), np.linalg.norm(positive)
    return np.array([
        a, np.sqrt(np.mean(action**2)), peak, mass, mass**2, a * peak, a * mass,
    ])


@dataclass(frozen=True)
class Design:
    relevance: np.ndarray
    prior: np.ndarray
    evidence: local.Evidence


def design(sentences, request, features, scores, idf):
    q = np.stack([features[w] for w in request])
    weights = idf[[local._bucket(w, BUCKETS) for w in request]]
    relevance, priors, evidence = [], [], []
    for sentence in sentences:
        terms = np.stack([features[w] for w in sentence])
        action, cue, priority = np.stack([scores[w] for w in sentence]).T
        relevance.append(_interaction(terms, q, request, sentence, weights))
        priors.append(_prior(action, priority))
        evidence.append(local._local(action, cue))
    heads = (np.stack(column) for column in zip(*evidence, strict=True))
    return Design(np.stack(relevance), np.stack(priors), local.Evidence(np.empty((len(sentences), 0)), *heads))


def select(scores):
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected finite sentence scores")
    winners = np.flatnonzero(scores == scores.max())
    return int(winners[0]) if len(winners) == 1 else None


def components(state, x):
    return x.relevance @ state["contrast"], x.prior @ state["residual"]


def decisions(state, x):
    relevance, prior = components(state, x)
    joint = np.column_stack((x.relevance, x.prior)) @ state["joint"]
    indices = {
        "matched": select(relevance + prior), "joint_rank": select(joint),
        "query_only": select(relevance), "no_request": select(prior),
    }
    e = x.evidence
    output = {k: local._routed(e, state, index, 0) for k, index in indices.items()}
    best = indices["matched"]
    pooled = local.Evidence(*(v.mean(axis=0, keepdims=True) for v in (e.rank, e.route, e.shared, e.binding)))
    output["no_retrieval"] = local._routed(pooled, state, 0, 0)
    output["permuted_text"] = local._routed(e, state, best, 1)
    output["direct"] = np.zeros(2)
    output["no_binding"] = np.zeros(2)
    if best is not None:
        output["direct"] = np.concatenate((e.shared[best], e.binding[best])) @ state["direct"]
        output["no_binding"] = np.full(2, e.shared[best] @ state["shared"][:, 0])
    return output, indices


def encode(state, sentences, request, rows):
    vocabulary = dict.fromkeys(w for s in (*sentences, request) for w in s)
    features, scores = project(state, vocabulary, rows)
    return design(sentences, request, features, scores, state["idf"]), features, scores


def endpoints(state, messages, *, rows):
    validate(state)
    sentences, request = local.parse(messages)
    if not sentences or not request:
        return np.zeros(2)
    x, _, _ = encode(state, sentences, request, rows)
    index = select(sum(components(state, x)))
    pair = local._routed(x.evidence, state, index, 0)
    if not np.isfinite(pair).all():
        raise ValueError("Nonfinite endpoints")
    return pair


def predict(state, messages, p_sad, *, rows):
    if (
        isinstance(p_sad, (bool, np.bool_)) or not isinstance(p_sad, (int, float, np.integer, np.floating))
        or not 0 <= p_sad <= 1
    ):
        raise ValueError("Expected a finite probability")
    left, right = endpoints(state, messages, rows=rows)
    p = float(p_sad)
    with np.errstate(over="raise", invalid="raise"):
        return np.float32((1.0 - p) * left + p * right)
