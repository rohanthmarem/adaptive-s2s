import itertools
import json
import time
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from scripts import v6_copy_reply as surface
from scripts import v6_span_reply_capture as capture


def terms(prior):
    words = tuple(word.casefold() for word in surface.tokens((prior,)))
    return {(w,) for w in words} | set(itertools.pairwise(words))


def lexicon(rows):
    topics = defaultdict(set)
    for row in rows:
        for entry in terms(row.prior):
            topics[entry].add(row.topic)
    return tuple(sorted(entry for entry, seen in topics.items() if len(seen) >= 5))


def design(priors, vocab):
    indices = {term: i for i, term in enumerate(vocab, 1)}
    features = np.zeros((len(priors), len(indices) + 1))
    features[:, 0] = 1
    for i, prior in enumerate(priors):
        for feature in terms(prior):
            if feature in indices:
                features[i, indices[feature]] = 1
    return features


def optimize(x, y):
    if (
        x.ndim != 2
        or not x.shape[1]
        or x.dtype != np.float64
        or not np.isfinite(x).all()
        or not (x[:, 0] == 1).all()
        or y.dtype != np.bool_
        or y.shape != (len(x),)
        or not 0 < y.sum() < len(y)
    ):
        raise ValueError("Invalid evidence training batch")
    masses = np.where(y, 0.5 / y.sum(), 0.5 / (~y).sum())
    signed = np.where(y, -1.0, 1.0)
    penalty = np.full(x.shape[1], 0.01)
    penalty[0] = 0.0

    def loss(w):
        return float(
            masses @ np.logaddexp(0.0, signed * (x @ w)) + 0.5 * (penalty @ (w * w))
        )

    w = np.zeros(x.shape[1])
    history = [loss(w)]
    for _ in range(12):
        z = x @ w
        p = np.exp(-np.logaddexp(0.0, -z))
        grad = x.T @ (masses * (p - y)) + penalty * w
        hessian = (x.T * (masses * p * (1 - p))) @ x + np.diag(penalty)
        direction = np.linalg.solve(hessian, grad)
        if not np.isfinite(direction).all():
            raise ValueError("Evidence optimizer breakdown")
        for power in range(21):
            update = w - direction * 2.0 ** (-power)
            current = loss(update)
            if current <= history[-1]:
                w = update
                break
        history.append(loss(w))
    return w, history


@dataclass(frozen=True, slots=True)
class Gate:
    vocab: tuple[tuple[str, ...], ...]
    weights: np.ndarray

    def __post_init__(self):
        if (
            self.weights.dtype != np.float64
            or self.weights.shape != (1 + len(self.vocab),)
            or not np.isfinite(self.weights).all()
            or not all(
                type(entry) is tuple
                and len(entry) in (1, 2)
                and all(type(w) is str and w and w == w.casefold() for w in entry)
                for entry in self.vocab
            )
            or tuple(sorted(set(self.vocab))) != self.vocab
        ):
            raise ValueError("Invalid evidence model")

    def margin(self, prior):
        return float(design((prior,), self.vocab)[0] @ self.weights)

    def permits(self, prior):
        return self.margin(prior) > 0


def fit(rows, truth):
    keys = lexicon(rows)
    x = design(tuple(row.prior for row in rows), keys)
    w, trace = optimize(x, truth)
    return Gate(keys, w), {
        "terms": len(keys),
        "objective": trace,
        "positive": int(truth.sum()),
        "rows": len(rows),
    }


def train(rows):
    if len({row.prior for row in rows}) != len(rows):
        raise ValueError("Non-unique evidence examples")
    y = np.array([bool(row.selected) for row in rows])
    topics = sorted({row.topic for row in rows})
    folds = np.array([topics.index(row.topic) % 4 for row in rows])
    held = np.empty_like(y)
    sizes, counts = [], []
    for f in range(4):
        mask = folds == f
        valid = np.flatnonzero(mask)
        if not len(valid):
            raise ValueError("Evidence fold is empty")
        gate, stats = fit([rows[i] for i in np.flatnonzero(~mask)], y[~mask])
        held[mask] = [gate.permits(rows[i].prior) for i in valid]
        sizes.append(len(valid))
        counts.append(stats["terms"])
    metrics = {
        "held_topics": {
            "topics": len(topics),
            "fold_sizes": sizes,
            "fold_terms": counts,
            "correct": int((held == y).sum()),
            "miss": int((~held & y).sum()),
            "false": int((held & ~y).sum()),
        }
    }
    gates = {}
    rng = np.random.Generator(np.random.PCG64(296477))
    for key, truth in (("true", y), ("permuted", rng.permutation(y))):
        gates[key], metrics[key] = fit(rows, truth)
    return gates, metrics


def arrays(gates):
    if (
        set(gates) != {"true", "permuted"}
        or gates["true"].vocab != gates["permuted"].vocab
    ):
        raise ValueError("Expected matched gate vocabulary")
    vocab = json.dumps(gates["true"].vocab, separators=(",", ":")).encode()
    return {
        "vocab": np.frombuffer(vocab, np.uint8),
        **{key: g.weights for key, g in gates.items()},
    }


def restore(raw):
    if (
        set(raw) != {"vocab", "true", "permuted"}
        or raw["vocab"].dtype != np.uint8
        or raw["vocab"].ndim != 1
    ):
        raise ValueError("Evidence archive schema")
    vocab = json.loads(raw["vocab"].tobytes())
    if type(vocab) is not list or any(type(k) is not list for k in vocab):
        raise ValueError("Noncanonical evidence terms")
    return {k: Gate(tuple(map(tuple, vocab)), raw[k]) for k in ("true", "permuted")}


def generate(state, gate, prior, arm, sign):
    start = time.perf_counter_ns()
    if type(sign) is not int or (arm, sign) not in capture.views("p46"):
        raise ValueError("Unknown evidence intervention")
    if gate.permits(prior):
        cost = time.perf_counter_ns() - start
        reply = capture.forecast(state, prior, arm, sign)
        return replace(reply, timings_ns=tuple(t + cost for t in reply.timings_ns))
    tagged = time.perf_counter_ns() - start
    decoder = state.decoder
    history = surface.START
    strength = surface.strength(sign, arm == "no_action")
    size = len(decoder.contexts)
    words = surface.tokens((prior,))
    empty = surface.progress(0, 0)
    pieces, ops = [], []
    for i in range(surface.CAP):
        rows = [
            decoder.contexts[k]
            for k in surface.context(history, empty)
            if k in decoder.contexts
        ]
        logits = decoder.weights[rows].sum(0) + strength * decoder.weights[
            [r + size for r in rows]
        ].sum(0)
        logits[1 : len(surface.SPECIAL)] = -np.inf
        op = int(np.argmax(logits))
        piece, origin = surface.emit(decoder.vocabulary, op, words, (), 0)
        if origin != -1:
            raise ValueError("Unexpected copy operation on empty support")
        ops.append(op)
        pieces.append(piece)
        if i == 0:
            first = time.perf_counter_ns() - start
        if op == surface.EOS:
            break
        history = history[1], op
    text = "".join(pieces)
    clocks = tagged, first, time.perf_counter_ns() - start
    return surface.Reply(
        text, ops[-1] == surface.EOS, (), tuple(ops), (-1,) * len(ops), clocks
    )
