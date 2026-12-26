import math
from collections import Counter
from dataclasses import dataclass

from scripts.stress_understanding import (
    AUXILIARY,
    CLOSED,
    FUNCTION,
    tokens,
    top_occurrences,
)

NEGATION = frozenset(("not", "no", "never", "none", "nothing", "neither", "nor", "nobody", "without"))
CONTRAST = NEGATION | frozenset(
    ("but", "instead", "rather", "than", "unlike", "versus", "other", "else", "except", "only", "alternative")
)
REGULARIZATION = 0.1
STEPS = 64
FEATURES = (
    "copy",
    "lemma",
    "relation",
    "common_parent",
    "role",
    "domain",
    "unique_copy",
    "unique_lemma",
    "unique_relation",
    "unique_parent",
    "unique_role",
    "unique_domain",
    "novel_alternative",
    "near_contrast",
    "opening",
    "closing",
    "word_position",
    "copied_neighbor",
    "content_match",
    "functional_match",
    "local_prominence",
    "mention_rate",
    "novel_density",
    "residual_lm",
)


def dot(left, right):
    if hasattr(math, "sumprod"):
        return math.sumprod(left, right)
    return sum(a * b for a, b in zip(left, right, strict=True))


def opposites(db, one, two):
    for part, offset in one.senses:
        pos = {b"a": "adj", b"r": "adv", b"v": "verb", b"n": "noun"}[part]
        data = db.data[pos]
        words = data[offset : data.index(b"|", offset)].split()
        first = 4 + int(words[3], 16) * 2
        for p in range(first + 1, first + 1 + 4 * int(words[first]), 4):
            if words[p] == b"!" and (words[p + 2], int(words[p + 1])) in two.senses:
                return True
    return False


def opposition(db, left, right):
    a, b = set(left), set(right)
    if bool(a & NEGATION) != bool(b & NEGATION) and (a & b) - (FUNCTION | AUXILIARY | NEGATION):
        return "polarity"
    allowed = CLOSED | NEGATION
    for x in sorted((a - b) - allowed):
        one = db.concepts(x)
        for y in sorted((b - a) - allowed):
            two = db.concepts(y)
            if (
                one.relations & two.senses
                and opposites(db, one, two)
                or two.relations & one.senses
                and opposites(db, two, one)
            ):
                return "antonym"
    return ""


def traits(db, word, other):
    a, b = db.concepts(word), db.concepts(other)
    return (
        word == other,
        not a.forms.isdisjoint(b.forms) or not a.senses.isdisjoint(b.senses),
        not a.relations.isdisjoint(b.senses) or not b.relations.isdisjoint(a.senses),
        not a.parents.isdisjoint(b.parents),
        not a.slots.isdisjoint(b.slots),
        not a.domains.isdisjoint(b.domains),
    )


def support(db, speech, option, other):
    counts = Counter(option) - Counter(other)
    said = set().union(*map(set, speech))
    near = {i for j, w in enumerate(option) if w in CONTRAST for i in range(j - 2, j + 3)}
    n = len(option)
    vectors = []
    for i, parts in enumerate(speech):
        row = [0.0] * (len(FEATURES) - 1)
        for word in parts:
            for j, alt in enumerate(option):
                flags = traits(db, word, alt)
                if not any(flags):
                    continue
                strength = next(s for f, s in zip(flags, (1.0, 0.9, 0.75, 0.55, 0.5, 0.25), strict=True) if f)
                for k, f in enumerate(flags):
                    if f:
                        row[k] = 1.0
                        if counts[alt]:
                            row[6 + k] = 1.0
                novel = alt not in said and alt not in FUNCTION
                if novel:
                    row[12] = max(row[12], strength)
                    row[22] += strength / n
                if j in near:
                    row[13] = max(row[13], strength)
                row[14] = max(row[14], strength * (n - j) / n)
                row[15] = max(row[15], strength * (j + 1) / n)
                row[16] = max(row[16], strength * (1 - abs((i + 0.5) / len(speech) - (j + 0.5) / n)))
                if flags[0] and any(
                    0 <= i + step < len(speech) and 0 <= j + step < n and option[j + step] in speech[i + step]
                    for step in (-1, 1)
                ):
                    row[17] = 1.0
                kind = 19 if word in CLOSED else 18
                row[kind] = max(row[kind], strength)
                row[20] = max(row[20], strength / (1 + option.count(alt)))
                row[21] += strength / n
        vectors.append(row)
    return vectors


@dataclass(frozen=True)
class Alternates:
    differences: tuple
    neutral: float
    conflict: str

    @classmethod
    def build(cls, words, options, neutral, db):
        if not math.isfinite(neutral) or len(options) != 2:
            raise ValueError("Expected two alternatives and a finite neutral margin")
        speech = tuple(map(tokens, words))
        left, right = map(tokens, options)
        a, b = support(db, speech, left, right), support(db, speech, right, left)
        vectors = tuple(tuple(x - y for x, y in zip(u, v, strict=True)) for u, v in zip(a, b, strict=True))
        return cls(vectors, neutral, opposition(db, left, right))

    def features(self, selected, cued):
        if not math.isfinite(cued):
            raise ValueError("Expected a finite cue margin")
        n = len(self.differences)
        if len(set(selected)) != len(selected) or any(type(i) is not int or not 0 <= i < n for i in selected):
            raise ValueError("Invalid focus occurrences")
        if not selected or len(selected) == n:
            return (0.0,) * len(FEATURES)
        k = len(selected)
        features = []
        for column in zip(*self.differences, strict=True):
            foreground = sum(column[i] for i in selected)
            features.append(foreground / k - (sum(column) - foreground) / (n - k))
        features.append(math.tanh((cued - self.neutral) / 4))
        return tuple(features)


@dataclass(frozen=True)
class Ranker:
    weights: tuple
    threshold: float

    def guard(self, example):
        if example.conflict:
            return example.conflict
        return "confident_neutral" if abs(example.neutral) >= self.threshold else ""

    def score(self, example, positions, cued):
        if not positions or self.guard(example):
            return example.neutral
        return dot(self.weights, example.features(positions, cued))

    def interpret(self, words, codes, options, neutral, cued, db):
        if len(words) != len(codes):
            raise ValueError("Expected occurrence-aligned scores")
        representation = Alternates.build(words, options, neutral, db)
        margin = self.score(representation, top_occurrences(codes), cued)
        return None if margin == 0 else int(margin < 0)


def fit(samples):
    if not samples:
        raise ValueError("Empty training set")
    magnitudes = sorted(abs(example.neutral) for example, _, _, _ in samples)
    threshold = magnitudes[math.ceil(0.9 * len(magnitudes)) - 1]
    zero = Ranker((0.0,) * len(FEATURES), threshold)
    training = []
    for example, positions, margin, label in samples:
        if label not in (0, 1):
            raise ValueError("Invalid training label")
        if not zero.guard(example):
            training.append(tuple(x * (1 - 2 * label) for x in example.features(positions, margin)))
    if not training:
        raise ValueError("No fitting rows after neutral safeguards")
    n = len(training)
    scale = [math.sqrt(0.01 + dot(col, col) / n) for col in zip(*training, strict=True)]
    matrix = [tuple(v / s for v, s in zip(row, scale, strict=True)) for row in training]
    cols = list(zip(*matrix, strict=True))
    step = 1 / (REGULARIZATION + 0.25 * sum(dot(row, row) for row in matrix) / n)
    w = [0.0] * len(FEATURES)
    for _ in range(STEPS):
        residuals = [1 / (1 + math.exp(min(60, dot(w, row)))) for row in matrix]
        w = [
            v + step * (dot(residuals, col) / n - REGULARIZATION * v) for v, col in zip(w, cols, strict=True)
        ]
    return Ranker(tuple(v / s for v, s in zip(w, scale, strict=True)), threshold)
