from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from scripts import v6_local_choice as model


@dataclass(frozen=True)
class Pair:
    sentences: tuple[tuple[str, ...], ...]
    request: tuple[str, ...]
    signs: tuple[int, int]
    cell: int


def development():
    from scripts import v6_tone_memory_data as data

    views = {}
    for block in range(len(data.TRAIN) * len(data.TRAIN_STYLES)):
        pair, j = divmod(block, len(data.TRAIN_STYLES))
        for mirror in (0, 1):
            views[block, mirror] = list(data._histories(
                data.TRAIN_STYLES[j], data.TRAIN_TOPICS[pair], j % 2 ^ mirror, False,
            ))
    result = []
    for row in data.panel("train"):
        if row.messages[1][1] != views[row.block, 0][row.history]:
            raise ValueError("Different training utterance")
        signs = tuple(2 * int(row.permission(v)) - 1 for v in data.VOICES)
        for mirror in (0, 1):
            previous = views[row.block, mirror][row.history]
            sentences, request = model.parse((("user", previous), row.messages[-1]))
            result.append(Pair(sentences, request, signs, 4 * row.block + 2 * row.side + mirror))
    if len({(r.sentences, r.request) for r in result}) != len(result) or len(result) != 640:
        raise ValueError("Incomplete counterbalanced language training set")
    return result


def _changed(left, right):
    start = 0
    while start < min(len(left), len(right)) and left[start] == right[start]:
        start += 1
    end = 0
    while end < min(len(left), len(right)) - start and left[-end - 1] == right[-end - 1]:
        end += 1
    return left[start:len(left) - end]


def supervise(pairs):
    def without(pair, i):
        return pair.request, pair.sentences[:i], pair.sentences[i + 1:]

    index = defaultdict(set)
    for r in pairs:
        for i, sentence in enumerate(r.sentences):
            index[without(r, i), r.signs].add(sentence)
    support, phrases, cues = [], {}, set()
    for r in pairs:
        flip = tuple(-v for v in r.signs)
        options = [index.get((without(r, i), flip)) for i in range(len(r.sentences))]
        changed = [i for i, alternatives in enumerate(options) if alternatives]
        if len(changed) != 1:
            raise ValueError("Expected one causally identified training sentence")
        k, = changed
        support.append(k)
        sentence = r.sentences[k]
        for alternate in options[k]:
            if r.signs[0] == r.signs[1]:
                span = _changed(sentence, alternate)
                if not span or phrases.setdefault(span, r.signs[0]) != r.signs[0]:
                    raise ValueError("Ambiguous changed action")
            elif len(sentence) == len(alternate):
                diff = [(a, b) for a, b in zip(sentence, alternate, strict=True) if a != b]
                if len(diff) == 2 and diff[0] == diff[1][::-1]:
                    cues.update(diff[0])
    cues.difference_update(w for phrase in phrases for w in phrase)
    if len(cues) != 2 or set(phrases.values()) != {-1, 1}:
        raise ValueError("Training interventions do not identify action and cue contrasts")
    return support, phrases, sorted(cues)


def _context(sentence, phrases):
    keep = set(range(len(sentence)))
    for k in range(len(sentence)):
        for phrase in phrases:
            if sentence[k:k + len(phrase)] == phrase:
                keep.difference_update(range(k, k + len(phrase)))
    return frozenset(sentence[i] for i in keep)


def word_targets(pairs, alignment):
    support, phrases, cues = alignment
    signs, counts = Counter(), Counter()
    for phrase, sign in sorted(phrases.items()):
        for i, w in enumerate(phrase):
            signs[w] += sign / np.sqrt(1 + i)
            counts[w] += 1
    uses = defaultdict(set)
    for pair, k in zip(pairs, support, strict=True):
        for i, sentence in enumerate(pair.sentences):
            uses[sentence].add(i == k)
    contexts = [set(), set()]
    for sentence, roles in uses.items():
        contexts[int(roles == {True})].add(_context(sentence, phrases))
    if not all(contexts):
        raise ValueError("Training needs both scoped and general instructions")
    base, general = [Counter(w for group in groups for w in group) for groups in contexts]
    axis = dict(zip(cues, (-1, 1), strict=True))
    vocabulary = sorted({w for r in pairs for s in (*r.sentences, r.request) for w in s})
    return {
        w: (
            signs[w] / (1 + counts[w] + 2 * (base[w] + general[w])),
            axis.get(w, 0),
            general[w] / len(contexts[1]) - base[w] / len(contexts[0]),
        )
        for w in vocabulary
    }


def _ridge(x, y):
    if not len(x):
        raise ValueError("Empty supervision")
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * (0.01 * len(x)), x.T @ y)


def _heads(design, signs):
    changes = signs[:, 0] != signs[:, 1]
    return (
        _ridge(design.route, 2.0 * changes - 1),
        _ridge(design.shared[~changes], signs[~changes, 1]),
        _ridge(design.binding[changes], signs[changes, 1]),
    )


def _permutation(labels, cells):
    rng = np.random.Generator(np.random.PCG64(58061))
    permuted = np.empty_like(labels)
    for cell in np.unique(cells):
        indices = np.flatnonzero(cells == cell)
        permuted[indices] = labels[rng.permutation(indices)]
    return permuted


def fit(pairs, *, rows):
    alignment = supervise(pairs)
    support = alignment[0]
    targets = word_targets(pairs, alignment)
    center = np.mean([rows(w) for w in targets], axis=0) if rows is not None else np.zeros(model.WIDTH)
    features = {w: model.vector(w, center, rows) for w in targets}
    x = np.stack(list(features.values()))
    gram = x @ x.T + np.eye(len(x)) * 0.1
    projection = x.T @ np.linalg.solve(gram, np.array(list(targets.values())))
    scores = dict(zip(features, x @ projection, strict=True))
    rank, route, shared, binding = [], [], [], []
    for r, k in zip(pairs, support, strict=True):
        for mask in (False, True):
            design = model.evidence(r.sentences, r.request, features, scores, mask_peak=mask)
            rank.extend(design.rank[k] - other for i, other in enumerate(design.rank) if i != k)
            if not mask:
                route.append(design.route[k])
                shared.append(design.shared[k])
                binding.append(design.binding[k])
    design = model.Evidence(*(np.stack(v) for v in (rank, route, shared, binding)))
    signs = np.asarray([r.signs for r in pairs], np.float64)
    permuted = _permutation(signs, np.asarray([r.cell for r in pairs]))
    heads = dict(zip(
        ("route", "shared", "binding"),
        (np.column_stack(columns) for columns in zip(_heads(design, signs), _heads(design, permuted), strict=True)),
        strict=True,
    ))
    state = {
        "center": center, "projection": projection, "rank": _ridge(design.rank, np.ones(len(rank))),
        "direct": _ridge(np.column_stack((design.shared, design.binding)), signs), **heads,
    }
    model.validate(state)
    return state
