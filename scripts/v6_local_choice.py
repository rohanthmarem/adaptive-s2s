from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from scripts.v6_local_choice_rows import WIDTH, reader as reader


WORD = re.compile(r"[^\W_]+", re.UNICODE)
BREAK = re.compile(r"[.!?;\n。？！；]+")
TAG = re.compile(r"\[[^]\n]*:[^]\n]*\]|<\|")
DIM = WIDTH + 2048 + 1024
LAYOUT = {
    "center": (WIDTH,), "projection": (DIM, 3), "rank": (12,),
    "route": (4, 2), "shared": (4, 2), "binding": (11, 2), "direct": (15, 2),
}
VARIANTS = ("matched", "direct", "permuted_text", "no_request", "no_binding")


def validate(state):
    if set(state) != set(LAYOUT) or any(
        type(x) is not np.ndarray or x.shape != LAYOUT[k] or x.dtype != np.float64 or not np.isfinite(x).all()
        for k, x in state.items()
    ):
        raise ValueError("Invalid local action reader")


def words(text):
    return tuple("#" if w.isdecimal() else w for w in WORD.findall(text.casefold()))


def parse(messages):
    if not messages or messages[-1][0] != "user":
        raise ValueError("Expected a terminal user request")
    turns = [text for role, text in messages if role == "user"]
    if any(not isinstance(s, str) or TAG.search(s) for s in turns):
        raise ValueError("Only untagged user words are permitted")
    sentences = tuple(t for s in turns[:-1] for chunk in BREAK.split(s) if (t := words(chunk)))
    return sentences, words(turns[-1])


def _bucket(text, n):
    return int.from_bytes(hashlib.blake2s(text.encode(), digest_size=4).digest(), "little") % n


@lru_cache(maxsize=2048)
def _letters(word):
    padded = "^" + word + "$"
    return tuple(
        _bucket(padded[j:j + n], 2048)
        for n in (3, 4, 5) for j in range(len(padded) - n + 1)
    ), _bucket(word, 1024)


def vector(word, center, rows):
    x = np.zeros(DIM)
    if rows is not None:
        value = rows(word) - center
        x[:WIDTH] = value * (np.sqrt(0.7) / max(np.linalg.norm(value), 1e-12))
    grams, identity = _letters(word)
    section = x[WIDTH:WIDTH + 2048]
    section[list(grams)] = np.sqrt(0.2 / len(set(grams)))
    x[WIDTH + 2048 + identity] = np.sqrt(0.1)
    return x


def _order(v):
    mass = np.abs(v)
    length = mass.sum() + 0.1
    position = np.linspace(-1, 1, len(v))
    rank = 2 * np.cumsum(mass) - mass - mass.sum()
    return np.asarray((
        (v @ position) / length,
        (v @ rank) / length**2,
        ((v * mass) @ position) / (mass @ mass + 0.1),
    ))


def _local(action, cue):
    high, low = cue.max(initial=0), -cue.min(initial=0)
    route = np.array([1.0, high + low, high * low, cue @ cue])
    mass = np.abs(action)
    shared = np.array([
        action.sum() / (np.sqrt(len(action)) + 1),
        action.max(initial=0) + action.min(initial=0),
        (action @ mass) / (mass.sum() + 0.1),
        action.sum() / (mass.sum() + 0.1),
    ])
    distance = np.abs(np.arange(1 - len(action), len(action)))
    proximity = [
        (action @ np.convolve(cue, np.exp(-distance / radius), mode="valid")) / (mass.sum() + 0.1)
        for radius in (2, 6)
    ]
    binding = np.concatenate((np.outer(_order(action), _order(cue)).ravel(), 0.25 * np.asarray(proximity)))
    return route, shared, binding


def _parallel(sentence, sentences):
    longest = 0
    for other in sentences:
        if other == sentence:
            continue
        size = min(len(sentence), len(other), 3)
        length = next((j for j in range(size) if sentence[j] != other[j]), size)
        longest = max(longest, length)
    return longest / 3


def _overlap(sentence, request, features):
    if not request:
        return 0.0, 0.0
    weight = np.array([min(len(w) / 6, 1.0) ** 2 for w in request])
    same = np.array([w in sentence for w in request])
    a = np.stack([features[w] for w in request])
    b = np.stack([features[w] for w in sentence])
    affinity = np.maximum(0.0, a @ b.T).max(axis=1)
    return (weight * same).max(), (weight * affinity).max()


@dataclass(frozen=True)
class Evidence:
    rank: np.ndarray
    route: np.ndarray
    shared: np.ndarray
    binding: np.ndarray


def evidence(sentences, request, features, scores, *, mask_peak=False):
    design = []
    for i, sent in enumerate(sentences):
        a, c, priority = np.stack([scores[w] for w in sent]).T
        route, shared, binding = _local(a, c)
        exact, similarity = _overlap(sent, request, features)
        repeated = _parallel(sent, sentences)
        recency = (i + 1) / len(sentences)
        importance = np.maximum(priority, 0.0)
        if mask_peak:
            importance[importance.argmax()] = 0.0
        global_mass = np.linalg.norm(importance)
        rank = np.array([
            2 * exact, similarity, 2 * exact * repeated, similarity * repeated,
            np.max(np.abs(a)), route[2] * 0.5, float("#" in sent),
            0.5 * recency, 1.5 * recency * (1 - repeated), global_mass,
            global_mass * recency, global_mass * (1 - repeated),
        ])
        design.append((rank, route, shared, binding))
    return Evidence(*(np.stack(column) for column in zip(*design, strict=True)))


def _select(design, state, *, request=True):
    x = design.rank
    scores = x @ state["rank"] if request else x[:, 4:] @ state["rank"][4:]
    indices = np.flatnonzero(scores == scores.max())
    return int(indices[0]) if len(indices) == 1 else None


def _routed(design, state, index, column):
    if index is None:
        return np.zeros(2)
    route = design.route[index] @ state["route"][:, column]
    if route > 0:
        contrast = design.binding[index] @ state["binding"][:, column]
        return np.array([-contrast, contrast])
    if route < 0:
        return np.full(2, design.shared[index] @ state["shared"][:, column])
    return np.zeros(2)


def variants(state, messages, *, rows):
    validate(state)
    if rows is None and state["projection"][:WIDTH].any():
        raise ValueError("The semantic reader requires verified Qwen rows")
    sentences, request = parse(messages)
    if not sentences or not request:
        return {name: np.zeros(2) for name in VARIANTS}
    vocabulary = dict.fromkeys(w for tokens in (*sentences, request) for w in tokens)
    features = {w: vector(w, state["center"], rows) for w in vocabulary}
    scores = dict(zip(features, np.stack(list(features.values())) @ state["projection"], strict=True))
    design = evidence(sentences, request, features, scores)
    selected = _select(design, state)
    direct = shared = np.zeros(2)
    if selected is not None:
        x = np.concatenate((design.shared[selected], design.binding[selected]))
        direct = x @ state["direct"]
        shared = np.full(2, design.shared[selected] @ state["shared"][:, 0])
    output = {
        "matched": _routed(design, state, selected, 0),
        "permuted_text": _routed(design, state, selected, 1),
        "direct": direct,
        "no_request": _routed(design, state, _select(design, state, request=False), 0),
        "no_binding": shared,
    }
    if not all(np.isfinite(v).all() for v in output.values()):
        raise ValueError("Nonfinite local action")
    return output


def endpoints(state, messages, *, rows):
    return variants(state, messages, rows=rows)["matched"]


def predict(state, messages, p_sad, *, rows):
    if (
        isinstance(p_sad, (bool, np.bool_)) or not isinstance(p_sad, (float, int, np.floating, np.integer))
        or not 0 <= p_sad <= 1
    ):
        raise ValueError("Expected a finite SAD probability")
    a, b = endpoints(state, messages, rows=rows)
    p = float(p_sad)
    with np.errstate(over="raise", invalid="raise"):
        return np.float32((1.0 - p) * a + p * b)
