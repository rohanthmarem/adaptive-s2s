import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.v6_sympatheia_source import normalize


PLAN = Path("experiments/encoder_v6/tone_recovery_plan.json")
CFG = json.loads(PLAN.read_bytes())
HOLD = CFG["holdout"]
FEATURES = CFG["features"]
RIDGE = CFG["ridge"]
STOP = frozenset(HOLD["stop_words"].split())
EMOTIONS = tuple(FEATURES["emotion_words"].split())
MASK = frozenset(EMOTIONS)
BOUNDARY = re.compile(FEATURES["sentence_end"])
VIEWS = ("body", *FEATURES["controls"])


@dataclass(frozen=True, slots=True, repr=False)
class Query:
    prompt: str
    component: int
    replies: tuple[str, ...]

    def __post_init__(self):
        if (
            type(self.component) is not int or self.component < 0
            or not isinstance(self.prompt, str) or not normalize(self.prompt)
            or len(self.replies) != 4
            or any(not isinstance(x, str) or not normalize(x) for x in self.replies)
        ):
            raise ValueError("Expected one labeled reference quartet per query")


@dataclass(frozen=True, slots=True)
class Split:
    training: tuple[int, ...]
    held: tuple[int, ...]
    missing: tuple[int, ...]
    excluded_components: int


def _terms(query):
    return {
        w for w in normalize(query.prompt).split()
        if len(w) >= 3 and w.isalpha() and w not in STOP
    }


def split_indices(train, dev):
    if not train or not dev or {q.component for q in train} & {q.component for q in dev}:
        raise ValueError("Need disjoint nonempty training and development components")
    owners = defaultdict(set)
    frequency = Counter()
    for row in train:
        terms = _terms(row)
        frequency.update(terms)
        for term in terms:
            owners[term].add(row.component)
    limit = len(train) * HOLD["max_train_query_df_fraction"]
    held = defaultdict(list)
    for i, row in enumerate(dev):
        held[row.component].append(i)
    for indices in held.values():
        excluded, missing = set(), []
        for i in indices:
            topics = {w for w in _terms(dev[i]) if frequency[w] <= limit}
            if not topics:
                missing.append(i)
            for word in topics:
                excluded.update(owners[word])
        training = tuple(i for i, q in enumerate(train) if q.component not in excluded)
        yield Split(training, tuple(indices), tuple(missing), len(excluded))


@dataclass(frozen=True, slots=True, repr=False)
class Reply:
    query: tuple[str, ...]
    full: tuple[str, ...]
    opening: tuple[str, ...]
    body: tuple[str, ...]
    length: tuple[int, ...]
    echo: tuple[float, ...]
    emotion: tuple[int, ...]


def _tuples(words, n):
    return (words[i:i + n] for i in range(len(words) - n + 1))


def parse(prompt, text):
    query = tuple(normalize(prompt).split())
    full = tuple(normalize(text).split())
    end = BOUNDARY.search(text)
    first = len(normalize(text[:end.end()]).split()) if end else 0
    start = max(FEATURES["opening_words_min"], first)
    stop = start + FEATURES["body_words"]
    body = full[start:stop] if end and len(full) >= stop else ()
    other = sum(c not in ".?!" and unicodedata.category(c).startswith("P") for c in text)
    length = (len(full), len(text), text.count("."), text.count("?"), text.count("!"), other)
    echo = []
    for n in (1, 2):
        known = set(_tuples(query, n))
        count = sum(term in known for term in _tuples(full, n))
        echo.extend([count, count / max(1, len(full) - n + 1)])
    used = set(full)
    emotion = tuple(int(w in used) for w in EMOTIONS)
    return Reply(query, full, full[:start], body, length, tuple(echo), emotion)


def masked(reply, openings):
    hidden = MASK.union(reply.query)
    words = [None if w in hidden else w for w in reply.body]
    for i, triple in enumerate(_tuples(reply.body, 3)):
        if triple in openings:
            words[i:i + 3] = (None, None, None)
    return tuple(words)


def ngrams(words):
    terms = {w for w in words if w}
    terms.update(a + " " + b for a, b in zip(words, words[1:]) if a and b)
    return terms


def vocabulary(rows, owners):
    seen = defaultdict(set)
    for row, group in zip(rows, owners, strict=True):
        seen[group].update(row)
    counts = Counter(term for group in seen.values() for term in group)
    available = (term for term, n in counts.items() if n >= FEATURES["min_train_components"])
    return tuple(sorted(available, key=lambda k: (-counts[k], k))[:FEATURES["max_dimensions"]])


def assignments(n):
    rng = np.random.default_rng(RIDGE["shuffle_seed"])
    shape = (RIDGE["shuffles"] + 1, n, 4)
    orders = np.broadcast_to(np.arange(4), shape).copy()
    rng.permuted(orders[1:], axis=-1, out=orders[1:])
    return np.eye(4)[orders].transpose(1, 2, 0, 3).reshape(n, 4, -1)


def ridge(x, z, labels):
    n, width = x.shape
    if width == 0:
        return np.zeros((len(z), labels.shape[1]))
    primal = width <= n
    gram = x.T @ x if primal else x @ x.T
    gram.flat[::len(gram) + 1] += RIDGE["lambda"]
    projection = np.linalg.solve(gram, z.T if primal else x @ z.T).T
    if primal:
        projection = projection @ x.T
    scores = projection @ labels
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite recovery scores")
    return scores


def _matrices(view, training, held, owners):
    if view in ("length", "echo", "emotion"):
        x = np.asarray([getattr(r, view) for r, _ in training], np.float64)
        z = np.asarray([getattr(r, view) for r, _ in held], np.float64)
        mean, scale = x.mean(0), x.std(0)
        scale[scale == 0] = 1
        return (x - mean) / scale, (z - mean) / scale

    def features(rows):
        for reply, body in rows:
            yield ngrams(body if view == "body" else getattr(reply, view))

    columns = vocabulary(features(training), owners)
    index = {term: k for k, term in enumerate(columns)}

    def matrix(rows):
        values = np.zeros((len(rows), len(index)))
        for i, terms in enumerate(features(rows)):
            active = [index[t] for t in terms if t in index]
            if active:
                values[i, active] = 1 / np.sqrt(len(active))
        return values

    return matrix(training), matrix(held)


@dataclass(frozen=True, slots=True, repr=False)
class Scores:
    values: np.ndarray
    valid: np.ndarray
    shuffled: np.ndarray | None = None

    @classmethod
    def empty(cls, n, view):
        null = np.zeros((RIDGE["shuffles"], n, 4, 4)) if view == "body" else None
        return cls(np.zeros((n, 4, 4)), np.zeros((n, 4), bool), null)


def _training_rows(parsed, indices, openings):
    retained, training = [], []
    for i in indices:
        row = [(reply, masked(reply, openings)) for reply in parsed[i]]
        if all(any(body) for _, body in row):
            retained.append(i)
            training.extend(row)
    return retained, training


def _fit(training, owners, held, labels, predictions, indices):
    lexical = np.asarray([bool(reply.full) for reply, _ in held])
    shape = (len(predictions), len(indices), 4)
    for view in VIEWS:
        x, z = _matrices(view, training, held, owners)
        y = labels if view == "body" else labels[:, :4]
        values = ridge(x, z, y).reshape(*shape, -1, 4)
        valid = (lexical & z.any(1) if view == "body" else lexical).reshape(shape)
        for k, panel in enumerate(predictions.values()):
            result = panel[view]
            result.valid[indices] = valid[k]
            result.values[indices] = values[k, :, :, 0]
            if result.shuffled is not None:
                result.shuffled[:, indices] = values[k, :, :, 1:].transpose(2, 0, 1, 3)


def _range(values):
    return {"min": min(values), "median": float(np.median(values)), "max": max(values)}


def predict(train, dev, panels):
    if not panels or any(
        len(panel) != len(dev)
        or any(len(row) != 4 or any(not isinstance(s, str) for s in row) for row in panel)
        for panel in panels.values()
    ):
        raise ValueError("Expected an aligned four-response panel per arm")
    splits = list(split_indices(train, dev))
    y = assignments(len(train))
    parsed = [tuple(parse(q.prompt, x) for x in q.replies) for q in train]
    predictions = {
        arm: {view: Scores.empty(len(dev), view) for view in VIEWS} for arm in panels
    }
    sizes, incomplete, insufficient = [], [], 0
    for fold in splits:
        indices = [i for i in fold.held if i not in fold.missing]
        openings = {
            triple for i in fold.training for reply in parsed[i]
            for triple in _tuples(reply.opening, 3)
        }
        retained, training = _training_rows(parsed, fold.training, openings)
        sizes.append(len(retained))
        incomplete.append(len(fold.training) - len(retained))
        if len(retained) < HOLD["min_complete_train_quartets"]:
            insufficient += len(indices)
            continue
        if not indices:
            continue
        owners = [train[i].component for i in retained for _ in range(4)]
        labels = y[retained].reshape(len(training), -1)
        replies = (
            parse(dev[i].prompt, text)
            for panel in panels.values() for i in indices for text in panel[i]
        )
        held = [(reply, masked(reply, openings)) for reply in replies]
        _fit(training, owners, held, labels, predictions, indices)
    missing = sum(len(fold.missing) for fold in splits)
    return predictions, {
        "train_queries": len(train),
        "train_components": len({q.component for q in train}),
        "dev_queries": len(dev),
        "dev_components": len(splits),
        "missing_topic_queries": missing,
        "insufficient_train_queries": insufficient,
        "supported_queries": len(dev) - missing - insufficient,
        "excluded_components": _range([fold.excluded_components for fold in splits]),
        "excluded_queries": _range([len(train) - len(fold.training) for fold in splits]),
        "incomplete_quartets": _range(incomplete),
        "retained_quartets": _range(sizes),
    }
