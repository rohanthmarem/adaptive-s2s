from __future__ import annotations

import itertools
import json
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass

import numpy as np

from scripts import v6_copy_reply as surface
from scripts.v6_span_reply_lattice import LIMIT, Lattice


FIELDS = ("token", "document", "segment", "length")
PAYLOAD = (*FIELDS, "grammar")


@dataclass(frozen=True, slots=True)
class Vocabulary:
    common: frozenset[str]
    token: dict[str, int]
    document: dict[str, int]
    segment: dict[str, int]

    def shapes(self):
        return {
            "token": (1 + len(self.token), 6),
            "document": (1 + len(self.document), 3),
            "segment": (1 + len(self.segment), 4),
            "length": (LIMIT, 4),
        }


@dataclass(frozen=True, slots=True)
class Selector:
    vocab: Vocabulary
    weights: dict[str, np.ndarray]


@dataclass(frozen=True, slots=True)
class State:
    selector: Selector
    decoder: surface.State


def arrays(selector):
    vocab, weights = selector.vocab, selector.weights
    if set(weights) != set(FIELDS):
        raise ValueError("Wrong span parameters")
    for name, shape in vocab.shapes().items():
        w = weights[name]
        if type(w) is not np.ndarray or w.shape != shape or w.dtype != np.float64 or not np.isfinite(w).all():
            raise ValueError("Invalid span parameter tensor")
        if name != "length" and np.any(w[0] != 0):
            raise ValueError("Padding carries a score")
    for mapping in (vocab.token, vocab.document, vocab.segment):
        if not mapping or any(
            type(key) is not str or not key or type(index) is not int or index != i
            for i, (key, index) in enumerate(mapping.items(), 1)
        ):
            raise ValueError("Noncanonical feature map")
    if type(vocab.common) is not frozenset or not all(type(word) is str and word for word in vocab.common):
        raise ValueError("Invalid training word inventory")
    specification = [sorted(vocab.common), list(vocab.token), list(vocab.document), list(vocab.segment)]
    buffer = json.dumps(specification, separators=(",", ":")).encode()
    return {**weights, "grammar": np.frombuffer(buffer, np.uint8)}


def restore(items):
    if set(items) != set(PAYLOAD):
        raise ValueError("Wrong span packet fields")
    raw = items["grammar"]
    if type(raw) is not np.ndarray or raw.ndim != 1 or raw.dtype != np.uint8 or not 0 < raw.size <= 2 ** 22:
        raise ValueError("Invalid feature metadata")
    words, tokens, docs, shapes = json.loads(raw.tobytes())

    def index(names):
        return {key: i for i, key in enumerate(names, 1)}

    vocab = Vocabulary(frozenset(words), index(tokens), index(docs), index(shapes))
    selector = Selector(vocab, {k: items[k] for k in FIELDS})
    if not np.array_equal(arrays(selector)["grammar"], raw):
        raise ValueError("Noncanonical span metadata")
    return selector


def shape(word):
    return ".".join(k for k, _ in itertools.groupby(map(unicodedata.category, word)))


def _near(prefix, values, i):
    row = values[i:i + 5]
    for j, name in enumerate(row):
        yield f"{prefix}{j}:{name}"
    for j, (a, b) in enumerate(zip(row, row[1:])):
        yield f"{prefix}{j}:{a} {b}"


@dataclass(frozen=True, slots=True)
class Design:
    lattice: Lattice
    token: np.ndarray
    document: np.ndarray
    segment: np.ndarray

    def scores(self, weights):
        tokens = weights["token"][self.token].sum(axis=2)
        modes = weights["document"][self.document].sum(axis=1)
        runs = weights["segment"][self.segment] + weights["length"]
        return modes, self.lattice.edges(tokens, runs)


def features(vocab, sentences, *, build=False, lexical=True):
    lattice = Lattice([len(row) for row in sentences])
    token = np.zeros((*lattice.shape[:2], 19), np.int32)
    segment = np.zeros(lattice.shape, np.int32)
    documents = []

    def lookup(mapping, key):
        return mapping.setdefault(key, len(mapping) + 1) if build else mapping.get(key, 0)

    def pad(values):
        return ("_", "_", *values, "_", "_")

    for n, words in enumerate(sentences):
        kinds = tuple(map(shape, words))
        forms = tuple("=" + w if w in vocab.common else "*" for w in map(str.casefold, words))
        doc = ["bias", *(f"s:{k}:{min(v, 3)}" for k, v in sorted(Counter(kinds).items()))]
        if lexical:
            doc.extend("w:" + key for key in sorted(set(forms)))
        documents.append([lookup(vocab.document, key) for key in doc])
        types, keys = pad(kinds), pad(forms)
        for i in range(len(words)):
            row = ["bias", *_near("s", types, i)]
            if lexical:
                row.extend(_near("w", keys, i))
            token[n, i, :len(row)] = [lookup(vocab.token, key) for key in row]
            for k in range(min(LIMIT, len(words) - i)):
                segment[n, i, k] = lookup(vocab.segment, " ".join(kinds[i:i + k + 1]))
    document = np.zeros((len(documents), max(map(len, documents))), np.int32)
    for n, row in enumerate(documents):
        document[n, :len(row)] = row
    return Design(lattice, token, document, segment)


def select(selector, words, *, allow_gap=True, lexical=True):
    if type(lexical) is not bool:
        raise ValueError("Expected a boolean lexical switch")
    design = features(selector.vocab, (words,), lexical=lexical)
    return design.lattice.best(*design.scores(selector.weights), allow_gap=allow_gap)


def realize(state, prior_user_turns, action_margin, *, allow_gap=True, lexical=True, continuous=False, copy=True):
    start = time.perf_counter_ns()
    strength = surface.strength(action_margin, continuous)
    if type(copy) is not bool:
        raise ValueError("Invalid copy mode")
    words = surface.tokens(prior_user_turns)
    selected = select(state.selector, words, allow_gap=allow_gap, lexical=lexical)
    tagged = time.perf_counter_ns() - start
    decoder = state.decoder
    history, cursor = surface.START, 0
    size = len(decoder.contexts)
    pieces, ops, origins = [], [], []
    for i in range(surface.CAP):
        phase = surface.progress(cursor, len(selected))
        rows = [decoder.contexts[k] for k in surface.context(history, phase) if k in decoder.contexts]
        logits = decoder.weights[rows].sum(0) + strength * decoder.weights[[r + size for r in rows]].sum(0)
        if cursor >= len(selected) or not copy:
            logits[1:len(surface.SPECIAL)] = -np.inf
        op = int(np.argmax(logits))
        piece, origin = surface.emit(decoder.vocabulary, op, words, selected, cursor)
        pieces.append(piece)
        ops.append(op)
        origins.append(origin)
        if i == 0:
            first = time.perf_counter_ns() - start
        if op == surface.EOS:
            break
        cursor += int(origin >= 0)
        history = history[1], op
    text = "".join(pieces)
    clocks = tagged, first, time.perf_counter_ns() - start
    return surface.Reply(text, ops[-1] == surface.EOS, selected, tuple(ops), tuple(origins), clocks)
