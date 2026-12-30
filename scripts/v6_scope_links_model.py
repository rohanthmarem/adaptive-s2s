import math
import re
from dataclasses import dataclass

import numpy as np

from scripts import v6_topic_binding as binder
from scripts.v6_grounded_data import SYSTEM


ARMS = ("linked", "one_hop", "no_context", "shuffled", "crossed", "lexical", "binder")
LEARNED = ("linked", "no_context", "shuffled")
TOKEN = re.compile(r"[a-z]+(?:[-'][a-z]+)*|\d+|[,?!—]")
STEPS = 120
LIMIT = 4096


def _words(text):
    return tuple("#" if w.isdigit() else w for w in TOKEN.findall(text.lower()))


def _current(text):
    if not text.strip() or "[" in text or "]" in text or "\n" in text:
        raise ValueError("Expected plain current text")
    *definitions, active = text.removesuffix(".").split(". ")
    if any(not part.strip() for part in (*definitions, active)):
        raise ValueError("Empty clause")
    return definitions, active


def _bridges(definitions, request, vocabulary, crossed):
    if not definitions:
        return {}
    if len(definitions) != 2:
        raise ValueError("Expected a local pair of declarations")
    declarations = [set(_words(d)) for d in definitions]
    unique = [words - declarations[1 - i] for i, words in enumerate(declarations)]
    links = {}
    for i, words in enumerate(unique):
        destinations = unique[i ^ int(crossed)] & vocabulary
        for word in words.intersection(request) - vocabulary:
            links[word] = destinations
    return links


def _neighbors(prefix, masked, i):
    for delta in (-3, -2, -1, 1, 2, 3):
        j = i + delta
        word = masked[j] if 0 <= j < len(masked) else "_"
        yield f"{prefix}/{delta}/{word}"


def features(prior, current, *, mode="linked"):
    if mode not in ("linked", "one_hop", "crossed"):
        raise ValueError("Unknown path intervention")
    definitions, active = _current(current)
    query = _words(active)
    memory = tuple(_words(s) for s in prior)
    vocabulary = set().union(*memory)
    edges = _bridges(definitions, query, vocabulary, mode == "crossed") if mode != "one_hop" else {}
    destinations = {w: {w} | edges.get(w, set()) for w in query}
    frequency = {
        w: sum(not d.isdisjoint(sentence) for sentence in memory) for w, d in destinations.items()
    }
    masked_query = tuple("*" if frequency[w] else w for w in query)
    columns = []
    lexical = []
    for sentence in memory:
        hits = {
            i: tuple(j for j, noun in enumerate(sentence) if noun in destinations[w])
            for i, w in enumerate(query) if not destinations[w].isdisjoint(sentence)
        }
        positions = {j for js in hits.values() for j in js}
        masked = tuple("*" if j in positions else w for j, w in enumerate(sentence))
        keys = {"word/" + w for w in masked}
        keys.add(f"distinct/{len(positions)}")
        for i, indices in hits.items():
            multiplicity = "single" if frequency[query[i]] == 1 else "shared"
            keys.add("match/" + multiplicity)
            for family in ("any", multiplicity):
                keys.update(_neighbors("query/" + family, masked_query, i))
                for j in indices:
                    keys.update(_neighbors("prior/" + family, masked, j))
        columns.append(tuple(sorted(keys)))
        lexical.append(math.fsum(1 / frequency[w] for w in {query[i] for i in hits}))
    return tuple(columns), tuple(lexical)


def _visible(keys, local):
    return keys if local else tuple(k for k in keys if not k.startswith("query/"))


@dataclass(frozen=True, slots=True)
class Design:
    keys: tuple[str, ...]
    indices: np.ndarray
    lengths: np.ndarray
    labels: np.ndarray

    @classmethod
    def build(cls, records, local=True):
        columns = {}
        indices, lengths, labels = [], [], []
        for prior, current, selected in records:
            if len(prior) != 3 or selected not in range(3):
                raise ValueError("Unexpected train support")
            candidates, _ = features(prior, current)
            for keys in candidates:
                visible = _visible(keys, local)
                lengths.append(len(visible))
                indices.extend(columns.setdefault(k, len(columns)) for k in visible)
            labels.append(selected)
        if not 0 < len(columns) <= LIMIT or not labels or min(lengths) <= 0:
            raise ValueError("Invalid training feature budget")
        return cls(tuple(columns), np.asarray(indices), np.asarray(lengths), np.asarray(labels))


def optimize(design, *, shuffle=False):
    y = design.labels
    if shuffle:
        y = np.random.default_rng(295501).permutation(y)
    dim = len(design.keys)
    w = np.zeros(dim, np.float64)
    first, second = np.zeros_like(w), np.zeros_like(w)
    starts = np.cumsum(design.lengths) - design.lengths
    targets = np.arange(len(y)), y
    for step in range(1, STEPS + 1):
        scores = np.add.reduceat(w[design.indices], starts).reshape(len(y), 3)
        scores -= scores.max(1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(1, keepdims=True)
        probs[targets] -= 1
        residual = np.repeat(probs.ravel(), design.lengths)
        gradient = np.bincount(design.indices, weights=residual, minlength=dim) / len(y) + 1e-4 * w
        first = 0.9 * first + 0.1 * gradient
        second = 0.999 * second + 0.001 * gradient**2
        w -= 0.1 * (first / (1 - 0.9**step)) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
    if not np.isfinite(w).all():
        raise ValueError("Nonfinite learned selector")
    return dict(zip(design.keys, w.tolist(), strict=True))


def fit(records):
    design = Design.build(records)
    linked = optimize(design)
    shuffled = optimize(design, shuffle=True)
    del design
    return {"linked": linked, "shuffled": shuffled, "no_context": optimize(Design.build(records, False))}


def unique_top(scores):
    top = max(scores)
    return scores.index(top) if scores.count(top) == 1 else -1


def _select(columns, weights, local=True):
    return unique_top(tuple(
        math.fsum(weights.get(k, 0.0) for k in _visible(keys, local)) for keys in columns
    ))


def prior_binder(prior, current):
    glossary, active = _current(current)
    history = " ".join((prior[0], *(s + "." for s in glossary), *prior[1:]))
    messages = (("system", SYSTEM), ("user", history), ("assistant", "Okay."), ("user", active))
    result = binder.bind(messages)
    if result.status != "matched":
        return -1
    retained = set(re.split(r"(?<=[.!?]) ", result.matched[1][1]))
    alternative = set(re.split(r"(?<=[.!?]) ", result.wrong[1][1]))
    shared = retained - alternative
    return prior.index(next(iter(shared))) if len(shared) == 1 and shared.issubset(prior) else -1


class Selector:
    def __init__(self, weights):
        if (
            set(weights) != set(LEARNED)
            or any(not 0 < len(w) <= LIMIT for w in weights.values())
            or any(type(x) is not float or not math.isfinite(x) for w in weights.values() for x in w.values())
            or set(weights["shuffled"]) != set(weights["linked"])
            or {k for k in weights["linked"] if not k.startswith("query/")} != set(weights["no_context"])
        ):
            raise ValueError("Bad selector checkpoint")
        self.weights = weights

    def predict(self, prior, current):
        columns, lexical = features(prior, current)
        primary = self.weights["linked"]
        return {
            "linked": _select(columns, primary),
            "one_hop": _select(features(prior, current, mode="one_hop")[0], primary),
            "no_context": _select(columns, self.weights["no_context"], local=False),
            "shuffled": _select(columns, self.weights["shuffled"]),
            "crossed": _select(features(prior, current, mode="crossed")[0], primary),
            "lexical": unique_top(lexical),
            "binder": prior_binder(prior, current),
        }
