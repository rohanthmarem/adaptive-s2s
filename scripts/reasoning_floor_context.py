from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import accumulate
from zlib import crc32

from reasoning_floor_data import FRAME, HISTORY, VOCAB, Word

HASH_WIDTH = 96
LEX = len(VOCAB)
TIME = 6 + LEX
ACTIVITY = 23
PAST = ACTIVITY + LEX + HASH_WIDTH
NATIVE = 42
MOMENTS = 4
POOL = NATIVE * MOMENTS
STATE = 320
LAYOUT = {
    "constant": 1,
    "word": LEX,
    "duration": TIME,
    "context": PAST,
    "raw": POOL,
    "guided": POOL,
    "lag": 1,
}
BOUNDARIES = tuple(accumulate(LAYOUT.values(), initial=0))
SLICES = {
    name: slice(BOUNDARIES[i], BOUNDARIES[i + 1]) for i, name in enumerate(LAYOUT)
}
WIDTH = BOUNDARIES[-1]


def coverage(events, start, end):
    last = start
    total = 0
    for item in events:
        if item.start >= end:
            break
        a = max(last, item.start)
        b = min(end, item.end)
        if b > a:
            total += b - a
            last = b
    return total / (end - start)


def preceding(events, cut):
    history = [event for event in events if event.start < cut]
    clipped = [min(cut, ev.end) for ev in history]
    gap = min(HISTORY, cut - max(clipped, default=cut - HISTORY))
    recent = [ev for ev in history if ev.end > cut - 2_000_000]
    return [
        math.log1p(gap / 100_000),
        float(gap == 0),
        float(gap < 200_000),
        float(gap < 800_000),
        math.log1p(len(recent)),
        *(
            coverage(history, cut - span, cut)
            for span in (160_000, 640_000, 2_560_000, HISTORY)
        ),
    ]


def lexical(events, cut):
    order = sorted(
        (e for e in events if e.text and e.end <= cut),
        key=lambda e: (e.end, e.start, e.text),
    )
    return [e.text for e in order[-8:]]


def history_hash(left, right):
    result = [0.0] * HASH_WIDTH

    def feature(name, value):
        key = crc32(name.encode("ascii"))
        result[key % HASH_WIDTH] += value if key & (1 << 31) else -value

    for side, tokens in (("u", left), ("p", right)):
        for lag, word in enumerate(reversed(tokens), 1):
            feature(side + " " + word, 1 / math.sqrt(lag))
        if tokens:
            feature(side + " end " + tokens[-1], 1)
        if len(tokens) > 1:
            feature(side + " two " + " ".join(tokens[-2:]), 0.7)
    return result


@dataclass(frozen=True, slots=True)
class Observation:
    lexical_index: int
    duration: tuple[float, ...]
    context: tuple[float, ...]
    overlap: bool

    def fill(self, output):
        output[SLICES["constant"]] = 1
        output[SLICES["word"]] = 0
        output[SLICES["word"].start + self.lexical_index] = 1
        output[SLICES["duration"]] = self.duration
        output[SLICES["context"]] = self.context


def observe(word: Word, events) -> Observation:
    prior = [
        e
        for e in events
        if e.key != word.key and e.start < word.end and e.end > word.start - HISTORY
    ]
    own = [e for e in prior if e.speaker == word.speaker]
    partner = [e for e in prior if e.speaker != word.speaker]
    previous_self = lexical(own, word.start)
    previous_partner = lexical(partner, word.start)
    taken = coverage(partner, word.start, word.end)
    first, last = word.span
    elapsed = word.end - word.start
    label = VOCAB.index(word.text)
    relative = math.log(elapsed / 320_000)
    duration = [
        relative,
        relative**2,
        (last - first) / 4,
        (first * FRAME - word.start) / 80_000,
        float(elapsed < 240_000),
        float(elapsed > 640_000),
    ]
    duration.extend(relative if i == label else 0 for i in range(LEX))
    activity = [
        *preceding(own, word.start),
        *preceding(partner, word.start),
        taken,
        float(taken > 0),
        float(taken >= 0.99),
        float(word.text in previous_self),
        float(word.text in previous_partner),
    ]
    if len(activity) != ACTIVITY:
        raise ValueError("Unexpected clock count")
    context = (
        activity
        + [taken if i == label else 0 for i in range(LEX)]
        + history_hash(previous_self, previous_partner)
    )
    return Observation(label, tuple(duration), tuple(context), taken > 0)


class Timeline:
    def __init__(self, events):
        self.events = events
        self.starts = [e.start for e in events]
        if self.starts != sorted(self.starts):
            raise ValueError("Word timeline must be ordered")
        self.latest = list(accumulate((e.end for e in events), max))

    def at(self, word):
        i = bisect_right(self.latest, word.start - HISTORY)
        j = bisect_left(self.starts, word.end)
        return observe(word, self.events[i:j])

    def delayed_activity(self, index):
        word = self.events[index]
        ceiling = word.end + 160_000
        for i in range(index + 1, len(self.events)):
            event = self.events[i]
            if event.start >= ceiling:
                break
            if event.speaker == word.speaker:
                return 1.0
        return 0.0
