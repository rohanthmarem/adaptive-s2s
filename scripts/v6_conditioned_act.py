from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np


READERS = ("product", "additive", "history_only", "local_only")
RIDGE = 0.01
TEMPERATURE = 0.125
TIE_GAP = 1e-10


def _words(value):
    return tuple(re.findall(r"[^\W_]+", value.casefold()))


def _grams(counts, words):
    counts.update((word,) for word in words)
    counts.update(zip(words, words[1:]))


def _views(messages):
    if not messages or messages[-1][0] != "user" or not (query := _words(messages[-1][1])):
        raise ValueError("Expected a nonempty final user utterance")
    history, local = Counter(), Counter()
    for role, content in messages[:-1]:
        if role != "user":
            continue
        for sentence in re.split(r"[.!?]+", content):
            words = _words(sentence)
            _grams(history, words)
            start = 0
            for offset in range(len(words) - len(query) + 1):
                if offset >= start and words[offset:offset + len(query)] == query:
                    _grams(local, words[start:offset])
                    start = offset + len(query)
            if start:
                _grams(local, words[start:])
    return query, history, local


def _counts(documents, terms):
    return np.asarray([[counts[term] for term in terms] for counts in documents], dtype=np.float64)


def _fit_view(documents, groups):
    terms = sorted(set().union(*documents))
    counts = _counts(documents, terms)
    use = np.logical_and.reduce([np.ptp(counts[group], axis=0) > 0 for group in groups])
    if not use.any():
        raise ValueError("No terms vary within every training query")
    vocabulary = [term for term, keep in zip(terms, use, strict=True) if keep]
    raw = json.dumps(vocabulary, ensure_ascii=False, separators=(",", ":")).encode()
    x = counts[:, use]
    mean, scale = x.mean(axis=0), x.std(axis=0) * np.sqrt(x.shape[1])
    return np.frombuffer(raw, np.uint8), mean, scale


def _transform(documents, state, name):
    terms = [tuple(term) for term in json.loads(state[name + ".vocabulary"].tobytes())]
    x = _counts(documents, terms)
    return (x - state[name + ".mean"]) / state[name + ".scale"]


def _design(history, local):
    intercept = np.ones((len(history), 1))
    both = np.column_stack((intercept, history, local))
    cross = (history[:, :, None] * local[:, None, :]).reshape(len(history), -1)
    return {
        "product": np.column_stack((both, cross)),
        "additive": both,
        "history_only": np.column_stack((intercept, history)),
        "local_only": np.column_stack((intercept, local)),
    }


def fit(messages, actions):
    targets = np.asarray(actions)
    if (
        not len(messages) or targets.shape != (len(messages), 3)
        or targets.dtype.kind not in "iu" or (targets < 0).any() or (targets > 3).any()
    ):
        raise ValueError("Expected one four-way action for each of three possible acts per example")
    queries, histories, locals_ = zip(*map(_views, messages), strict=True)
    groups = [[i for i, q in enumerate(queries) if q == query] for query in sorted(set(queries))]
    state = {}
    for name, documents in (("history", histories), ("local", locals_)):
        learned = _fit_view(documents, groups)
        for key, value in zip(("vocabulary", "mean", "scale"), learned, strict=True):
            state[name + "." + key] = value
    y = np.eye(4)[targets].reshape(len(messages), 12)
    design = _design(_transform(histories, state, "history"), _transform(locals_, state, "local"))
    for name, x in design.items():
        gram = x @ x.T
        dual = np.linalg.solve(gram + RIDGE * np.eye(len(x)), y)
        state[name + ".weights"] = x.T @ dual
    return state


def predict(state, messages):
    if not len(messages):
        raise ValueError("Empty message batch")
    _, histories, locals_ = zip(*map(_views, messages), strict=True)
    design = _design(_transform(histories, state, "history"), _transform(locals_, state, "local"))
    predictions = {}
    for name, x in design.items():
        scores = (x @ state[name + ".weights"]).reshape(-1, 3, 4)
        p = np.exp((scores - scores.max(axis=-1, keepdims=True)) / TEMPERATURE)
        predictions[name] = p / p.sum(axis=-1, keepdims=True)
    return predictions


def choose(scores):
    top = np.partition(scores, -2, axis=-1)[..., -2:]
    return np.where(top[..., 1] - top[..., 0] <= TIE_GAP, -1, scores.argmax(axis=-1)).astype(np.int8)


def _distributions(values, width, missing=False):
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any() or values.shape[-1] != width:
        raise ValueError("Invalid categorical probabilities")
    totals = values.sum(axis=-1, keepdims=True)
    if not (np.isclose(totals, 1, atol=1e-6, rtol=0) | (missing & (totals == 0))).all():
        raise ValueError("Invalid probability mass")
    return totals


def route(conditional, posterior, *, hard=False):
    table = np.asarray(conditional, np.float64)
    probs = np.asarray(posterior, np.float64)
    if table.ndim != 3 or table.shape[1:] != (3, 4) or probs.ndim != 2 or probs.shape[1] != 3:
        raise ValueError("Expected text by act by action and recording by act")
    _distributions(table, 4)
    mass = _distributions(probs, 3, missing=True)
    if hard:
        ties = (probs == probs.max(axis=1, keepdims=True)).sum(axis=1) > 1
        actions = choose(table).T[probs.argmax(axis=1)]
        actions[ties] = -1
    else:
        weights = probs / np.where(mass == 0, 1, mass)
        actions = choose(np.einsum("na,mac->nmc", weights, table))
    actions[mass[:, 0] == 0] = -2
    return actions
