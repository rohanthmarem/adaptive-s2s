from __future__ import annotations

import itertools
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from functools import partial
from time import perf_counter

import numpy as np
from v6_note_alignment import align

from adaptive_s2s.tick_alignment import TickAlignment, intervals
from adaptive_s2s.types import Transcript


@dataclass(frozen=True)
class Pairing:
    pairs: tuple[tuple[int, int], ...]
    reference: tuple[str, ...]
    observed: tuple[str, ...]
    distance: int

    def counts(self):
        return {
            "reference": dict(Counter(self.reference)),
            "observed": dict(Counter(self.observed)),
            "edits": self.distance,
        }


def canonical(surface):
    s = surface.strip().casefold().replace("’", "'").replace("‘", "'")
    while s and unicodedata.category(s[0]).startswith("P"):
        s = s[1:]
    while s and unicodedata.category(s[-1]).startswith("P"):
        s = s[:-1]
    return s if re.fullmatch("[a-z]+(?:'[a-z]+)*", s) else ""


def edit_cost(a, b):
    result = [list(range(len(b) + 1))]
    for i, x in enumerate(a):
        prev, row = result[-1], [i + 1]
        for j, y in enumerate(b):
            row.append(min(prev[j + 1] + 1, row[j] + 1, prev[j] + int(not x or x != y)))
        result.append(row)
    return result


def match(reference, observed):
    a, b = tuple(map(canonical, reference)), tuple(map(canonical, observed))
    forward, reverse = edit_cost(a, b), edit_cost(a[::-1], b[::-1])
    cost = forward[-1][-1]
    pairs = []
    left = ["unmatched" if x else "unsupported" for x in a]
    right = ["unmatched" if y else "unsupported" for y in b]
    for i, x in enumerate(a):
        if not x:
            continue
        after = reverse[len(a) - i - 1][::-1]
        options = []
        other = False
        for j, before in enumerate(forward[i]):
            if before + 1 + after[j] == cost:
                other = True
            if j < len(b) and before + int(x != b[j]) + after[j + 1] == cost:
                if x == b[j]:
                    options.append(j)
                else:
                    other = True
        if len(options) == 1 and not other:
            j = options[0]
            left[i] = right[j] = "matched"
            pairs.append((i, j))
        elif options:
            left[i] = "ambiguous"
            for j in options:
                right[j] = "ambiguous"
    if any(j >= k for (_, j), (_, k) in itertools.pairwise(pairs)):
        raise ValueError("Nonmonotone lexical mapping")
    return Pairing(tuple(pairs), tuple(left), tuple(right), cost)


def identity(transcript):
    return (
        transcript.text,
        transcript.source,
        transcript.model,
        transcript.asr_text,
        tuple((word.text, word.prob) for word in transcript.words),
    )


def check(original, candidate):
    if identity(original) != identity(candidate):
        raise ValueError("Retiming changed speech recognition")
    previous = 0.0
    for word in candidate.words:
        if not previous <= word.start <= word.end or not math.isfinite(word.end):
            raise ValueError("Invalid retimed word")
        previous = word.start


def anchored(audio, scores, part, spoken):
    if (
        audio.ndim != 1
        or part.ndim != 1
        or not audio.flags.c_contiguous
        or not part.flags.c_contiguous
        or not np.shares_memory(audio, part)
    ):
        raise ValueError("Expected an original mono waveform slice")
    offset = (part.ctypes.data - audio.ctypes.data) // audio.itemsize
    first = (offset + 319) // 320
    stop = (offset + len(part)) // 320
    shift = (first * 320 - offset) / 16000
    duration = len(part) / 16000 - shift
    times = intervals(scores[first:stop], [word.text for word in spoken.words], duration)
    if times is None:
        return spoken
    return replace(
        spoken,
        words=[
            replace(w, start=a + shift, end=min(len(part) / 16000, b + shift))
            for w, (a, b) in zip(spoken.words, times, strict=True)
        ],
    )


class Retimer:
    def __init__(self, path, graph):
        from benchmark_policy_check_asr import recognizer

        from adaptive_s2s.delivery_words import refine_times

        self.head = TickAlignment.load(path, graph)
        session, inverse = recognizer()
        self.teacher = partial(refine_times, aligner=(session, {v: k for k, v in inverse.items()}))

    def __call__(self, audio, raw: Transcript, hidden):
        started = perf_counter()
        scores = self.head.emissions(hidden)
        gamma = align(audio, raw, refine=partial(anchored, audio, scores))
        split = perf_counter()
        teacher = align(audio, raw, refine=self.teacher)
        finished = perf_counter()
        arms = {"whisper": raw, "gamma20": gamma, "wav2vec2": teacher}
        for transcript in arms.values():
            check(raw, transcript)
        times = {"gamma20": (split - started) * 1000, "wav2vec2": (finished - split) * 1000}
        return arms, times
