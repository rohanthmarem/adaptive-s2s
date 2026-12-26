from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from scripts.stress_understanding import Evidence, compare, tokens, top_occurrences


def lengths(source, target):
    table = [[0] * (len(target) + 1)]
    for x in source:
        row = [0]
        for j, y in enumerate(target):
            row.append(1 + table[-1][j] if x and x == y else max(row[-1], table[-1][j + 1]))
        table.append(row)
    return table


def preservation(source, target):
    n, m = len(source), len(target)
    prefix = lengths(source, target)
    suffix = lengths(source[::-1], target[::-1])
    optimum = prefix[n][m]
    for i, x in enumerate(source):
        possible = any(
            x and x == y and prefix[i][j] + 1 + suffix[n - i - 1][m - j - 1] == optimum
            for j, y in enumerate(target)
        )
        optional = any(prefix[i][j] + suffix[n - i - 1][m - j] == optimum for j in range(m + 1))
        yield 0 if not possible else 1 if optional else 2


def changed(words, options):
    source = tuple(map(tokens, words))
    left, right = [preservation(source, tuple(map(tokens, s.split()))) for s in options]
    return tuple((b - a) // 2 if abs(b - a) == 2 else 0 for a, b in zip(left, right, strict=True))


def anchors(evidence, codes):
    top_occurrences(codes)
    return tuple(
        tuple(x for d, x in zip(evidence, codes, strict=True) if d == sign and x is not None)
        for sign in (1, -1)
    )


def choose(evidence, codes):
    left, right = anchors(evidence, codes)
    if not left or not right or max(left) == max(right):
        return None
    return int(max(left) < max(right))


def randomized(evidence, codes):
    left, right = anchors(evidence, codes)
    if not left or not right:
        return 0.5
    groups = Counter(x for x in codes if x is not None)
    n = groups.total()

    def wins(p, q):
        count = lower = 0
        for _, size in sorted(groups.items()):
            if lower >= q:
                count += math.comb(lower, q) * (math.comb(lower - q + size, p) - math.comb(lower - q, p))
            lower += size
        return count

    a, b = len(left), len(right)
    all_assignments = math.comb(n, a) * math.comb(n - a, b)
    return (all_assignments + wins(a, b) - wins(b, a)) / (2 * all_assignments)


def shift(codes):
    values = [x for x in codes if x is not None]
    iterator = iter(values[-1:] + values[:-1])
    return tuple(next(iterator) if x is not None else None for x in codes)


def unaligned(words, options):
    a, b = (set(map(tokens, s.split())) for s in options)
    return tuple(int(w in b) - int(w in a) if w else 0 for w in map(tokens, words))


@dataclass(frozen=True)
class Candidates:
    changed: tuple[int, ...]
    independent: tuple[int, ...]
    dictionary: Evidence
    overlap: Evidence

    @classmethod
    def derive(cls, words, options, lexicon):
        return cls(
            changed(words, options),
            unaligned(words, options),
            compare(words, options, lexicon),
            compare(words, options, None, center=False),
        )

    def predict(self, codes, focus, other):
        if len(self.changed) != len(codes) or len(codes) != len(other):
            raise ValueError("Unaligned inputs")
        if any(codes[i] is None for i in focus):
            raise ValueError("Missing focus observation")
        ordered = tuple(i + 1 if v is not None else None for i, v in enumerate(codes))
        return {
            "contrast": choose(self.changed, codes),
            "neutral": choose(self.changed, tuple(None if v is None else 1 for v in codes)),
            "without_alignment": choose(self.independent, codes),
            "other": choose(self.changed, other),
            "shifted": choose(self.changed, shift(codes)),
            "position": choose(self.changed, ordered),
            "peak": Evidence(self.changed, False).choose(focus) if focus else None,
            "dictionary": self.dictionary.choose(focus) if focus else None,
            "dictionary_text": self.dictionary.choose(),
            "overlap": self.overlap.choose(focus) if focus else None,
            "overlap_text": self.overlap.choose(),
            "randomized": randomized(self.changed, codes),
        }


def both_orders(forward, reverse, codes, focus, other):
    a = forward.predict(codes, focus, other)
    b = reverse.predict(codes, focus, other)
    for name, x in a.items():
        y = b[name]
        if x is None and y is None:
            continue
        if x is None or y is None or not math.isclose(x + y, 1.0, abs_tol=1e-12):
            raise ValueError("Option-order dependence")
    return a
