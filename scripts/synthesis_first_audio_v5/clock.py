from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import asdict, dataclass
from functools import cached_property
from itertools import accumulate, pairwise

from inkling_duplex.interruption import CallSpan, ClipKey, ClipTiming, interrupted_word_count

ARMS = ("v4", "call_floor", "uniform", "reversed", "area_matched", "estimate")
REGIONS = ("early", "middle", "late")
RATE = 24000
STEP = 768
GAP = 4320
WORD = re.compile(r"""["'(“‘]*([a-zA-Z]+(?:['’][a-zA-Z]+)*)[,;:.!?"')”’]*""")
SEPARATION = re.compile(r"""(?<=[.!?])\s+|(?<=[.!?]["')\]”’])\s+""")


def spelling(word):
    match = WORD.fullmatch(word)
    if match is None:
        raise ValueError("Unresolved written token")
    letters = match.group(1)
    if len(letters) > 1 and letters.isupper():
        raise ValueError("Unresolved acronym")
    return letters.replace("’", "'").lower()


def region(p, samples):
    return REGIONS[min(2, 3 * p // samples)]


def callback_grid(samples):
    return range(STEP, samples, STEP)


def calls_for(text, samples, pauses):
    sentences = SEPARATION.split(text.strip())
    if len(sentences) == 1:
        return (CallSpan(text, 0, samples),)
    if len(pauses) != len(sentences) - 1 or any(b - a != GAP for a, b in pauses):
        return ()
    starts = [0, *(b for a, b in pauses)]
    ends = [*(a for a, b in pauses), samples]
    return tuple(CallSpan(s, a, b) for s, a, b in zip(sentences, starts, ends, strict=True))


def uniform(start, stop, count):
    return tuple(start + (k * (stop - start) + count - 1) // count for k in range(1, count + 1))


def match_area(start, ends):
    n = len(ends)
    stop = ends[-1]
    target = sum(ends)
    base = uniform(start, stop, n)

    def shift(offset):
        return tuple(
            min(stop - (n - i), max(start + i, v + offset)) for i, v in enumerate(base[:-1], 1)
        ) + (stop,)

    low, high = start - stop, stop - start
    while low < high:
        mid = (low + high + 1) // 2
        if sum(shift(mid)) <= target:
            low = mid
        else:
            high = mid - 1
    candidate = list(shift(low))
    residual = target - sum(candidate)
    following = shift(low + 1)
    for i in reversed(range(n - 1)):
        if residual and following[i] > candidate[i]:
            candidate[i] += 1
            residual -= 1
    if residual or sum(candidate) != target or any(a >= b for a, b in pairwise([start, *candidate])):
        raise ValueError("Mismatched monotone control")
    return tuple(candidate)


def thresholds(call, witnesses):
    start = witnesses[0]["start"]
    ends = tuple(w["end"] for w in witnesses)
    dt = [b - a for a, b in pairwise((start, *ends))]
    return {
        "call_floor": uniform(call.start, call.end, len(ends)),
        "uniform": uniform(start, ends[-1], len(ends)),
        "reversed": tuple(accumulate(reversed(dt), initial=start))[1:],
        "area_matched": match_area(start, ends),
        "estimate": ends,
    }


def estimate(calls, witnesses):
    edges = {k: [] for k in ARMS[1:]}
    if not calls:
        return {}, "ambiguous_call_geometry"
    if not witnesses:
        return {}, "missing_word_mapping"
    if len(witnesses) != sum(len(call.text.split()) for call in calls):
        return {}, "word_count_mismatch"
    first = 0
    for call in calls:
        tokens = call.text.split()
        group = witnesses[first:first + len(tokens)]
        first += len(tokens)
        previous = call.start
        for token, record in zip(tokens, group, strict=True):
            try:
                if spelling(token) != spelling(record["text"]):
                    return {}, "word_identity_mismatch"
            except ValueError:
                return {}, "unresolved_spelling"
            a, b = record["start"], record["end"]
            if type(a) is not int or type(b) is not int or not previous <= a < b <= call.end:
                return {}, "invalid_clock"
            previous = b
        for arm, samples in thresholds(call, group).items():
            if any(a >= b for a, b in pairwise((call.start, *samples))) or samples[-1] > call.end:
                raise ValueError("Impossible within-call end")
            edges[arm].extend(samples)
    return edges, "timed"


@dataclass(frozen=True)
class Estimate:
    text: str
    samples: int
    clip: ClipKey
    calls: tuple[CallSpan, ...]
    ends: dict[str, list[int]]
    status: str

    @cached_property
    def timing(self):
        if not self.calls:
            return None
        return ClipTiming(self.clip, self.text, self.samples, self.calls)

    def bounds(self, p):
        if self.calls:
            return self.timing.bounds(p)
        n = len(self.text.split())
        return (n if p == self.samples else 0, n if p else 0)

    def credits(self, p):
        original = interrupted_word_count(self.text, self.samples, p, clip=self.clip, timing=self.timing)
        if not self.ends:
            return dict.fromkeys(ARMS, original)
        return {"v4": original, **{arm: bisect_right(values, p) for arm, values in self.ends.items()}}

    def audit(self):
        points = {0, self.samples, *callback_grid(self.samples)}
        edges = [k for c in self.calls for k in (c.start, c.end)]
        edges.extend(p for samples in self.ends.values() for p in samples)
        for pos in edges:
            points.update(p for p in (pos - 1, pos, pos + 1) if 0 <= p <= self.samples)
        last = dict.fromkeys(ARMS, 0)
        for p in sorted(points):
            lower, upper = self.bounds(p)
            current = self.credits(p)
            if set(current) != set(ARMS) or any(not max(lower, last[k]) <= current[k] <= upper for k in ARMS):
                raise ValueError("Out-of-bounds or non-monotone history")
            last = current
        if any(v != len(self.text.split()) for v in last.values()):
            raise ValueError("Incomplete history at end")
        return len(points)

    def shared_prefix(self):
        grid = callback_grid(self.samples)
        if not grid:
            raise ValueError("No complete callback")
        best = []
        current = []
        for p in grid:
            values = self.credits(p)
            if values["v4"] == values["estimate"]:
                current = []
                continue
            current.append(p)
            if len(current) > len(best):
                best = list(current)
        if best:
            return best[(len(best) - 1) // 2], True
        return min(grid, key=lambda p: abs(2 * p - self.samples)), False

    def serialize(self):
        p, dispute = self.shared_prefix()
        return asdict(self) | dict(prefix=p, dispute=dispute, checked=self.audit(), prefix_credits=self.credits(p))

    @classmethod
    def restore(cls, row):
        return cls(row["text"], row["samples"], ClipKey(**row["clip"]),
                   tuple(CallSpan(**c) for c in row["calls"]), row["ends"], row["status"])
