from __future__ import annotations

import math
import random
import re
from collections import Counter
from dataclasses import dataclass

from inkling_duplex.reasoning import ReasoningPlan
from inkling_duplex.reasoning_numeric import _MEASURES, plan_numeric
from inkling_duplex.reasoning_quantity import _SMALL, _TENS, Unsupported

_NUMBER = {"hundred", "thousand", "point", "half", "quarter", "quarters", "third", "thirds"}
_OPERATORS = {
    "plus",
    "minus",
    "negative",
    "times",
    "multiplied",
    "divided",
    "multiply",
    "divide",
    "subtract",
    "add",
    "percent",
    "*",
    "/",
    "+",
    "-",
}
_UNIT_WORDS = {w for unit in _MEASURES for w in unit.split() if len(w) > 1}
_WORDS = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[-+*/]")


def tokens(text: str):
    words = _WORDS.findall(re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text.lower().replace("’", "'")))
    if len(words) > 128:
        raise Unsupported("alignment_length")
    return tuple("digit" if w.isdigit() else w for w in words)


def kind(word):
    if word in _SMALL:
        return "single" if _SMALL[word] < 10 else "teen"
    if word in _TENS:
        return "tens"
    if word in _NUMBER or word == "digit":
        return "number"
    if word in _OPERATORS:
        return "operator"
    if word in _UNIT_WORDS:
        return "unit"
    return "other"


def alignment(reference, hypothesis):
    n, m = len(reference), len(hypothesis)
    distance = [list(range(m + 1))]
    for i, a in enumerate(reference, 1):
        row = [i]
        before = distance[i - 1]
        for j, b in enumerate(hypothesis, 1):
            row.append(min(row[j - 1] + 1, before[j] + 1, before[j - 1] + int(a != b)))
        distance.append(row)
    pairs = []
    while n or m:
        if n and m and distance[n][m] == distance[n - 1][m - 1] + int(reference[n - 1] != hypothesis[m - 1]):
            n -= 1
            m -= 1
            pairs.append((reference[n], hypothesis[m]))
        elif n and distance[n][m] == distance[n - 1][m] + 1:
            n -= 1
            pairs.append((reference[n], None))
        else:
            m -= 1
            pairs.append((None, hypothesis[m]))
    return pairs[::-1]


def faults(reference, hypothesis):
    errors = set()
    gaps = set()
    j = 0
    for source, heard in alignment(reference, hypothesis):
        if source != heard:
            if kind(heard) != "other":
                errors.add(j)
            elif kind(source) != "other":
                gaps.add(j)
        j += heard is not None
    return errors, gaps


@dataclass(frozen=True)
class Event:
    index: int
    family: str
    bucket: str
    token: str
    context: str


def events(words):
    tags = ("start", *map(kind, words), "end")
    for i, w in enumerate(words):
        a, b, c = tags[i : i + 3]
        if b != "other":
            yield Event(i, "anchor", b, w, f"{a} {b} {c}")
    for i in range(len(words) + 1):
        a, b = tags[i : i + 2]
        if a not in ("other", "start") or b not in ("other", "end"):
            yield Event(i, "gap", "gap", "gap", f"{a} {b}")


@dataclass(frozen=True)
class Channel:
    totals: Counter
    mistakes: Counter
    strength: int

    @classmethod
    def train(cls, pairs, strength, *, shuffle=None):
        examples = {"anchor": [], "gap": []}
        for reference, heard in pairs:
            words = tokens(heard)
            error, gap = faults(tokens(reference), words)
            for event in events(words):
                examples[event.family].append(
                    (event, event.index in (error if event.family == "anchor" else gap))
                )
        counts = Counter()
        mistakes = Counter()
        for family, rows in examples.items():
            labels = [bad for _, bad in rows]
            if shuffle is not None:
                random.Random(f"{shuffle} {family}").shuffle(labels)
            for (e, _), bad in zip(rows, labels, strict=True):
                for key in (
                    (family, "all"),
                    (family, "type", e.bucket),
                    (family, "word", e.token),
                    (family, "neighbors", e.context),
                ):
                    counts[key] += 1
                    mistakes[key] += bad
        return cls(counts, mistakes, strength)

    def smoothed(self, key, prior):
        return (self.mistakes[key] + self.strength * prior) / (self.totals[key] + self.strength)

    def probability(self, event, mode):
        f = event.family
        base = (self.mistakes[f, "all"] + 1) / (self.totals[f, "all"] + 2)
        local = self.smoothed((f, "type", event.bucket), base)
        token = self.smoothed((f, "word", event.token), local)
        context = self.smoothed((f, "neighbors", event.context), local)
        if f == "gap":
            return 0.0 if mode == "token" else context
        return token if mode == "token" else (token + context) / 2

    def risk(self, text, mode="context"):
        observed = tuple(events(tokens(text)))
        if mode == "length":
            return sum(e.family == "anchor" for e in observed)
        if mode not in {"token", "context"}:
            raise ValueError("Invalid comparison")
        return 1 - math.prod(1 - self.probability(e, mode) for e in observed)


def retention_threshold(risks, retention):
    if not risks or not 0 < retention <= 1:
        raise ValueError("Missing calibration")
    return sorted(risks)[math.ceil(retention * len(risks)) - 1]


def gated(channel, cutoff, text, **kwargs):
    answer = plan_numeric(text, **kwargs)
    if answer is None or answer.action != "answer":
        return answer
    if channel.risk(text) <= cutoff:
        return answer
    return ReasoningPlan("clarify", "Could you repeat the calculation?", answer.domain)
