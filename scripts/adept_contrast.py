from __future__ import annotations

import math
from itertools import pairwise
from statistics import fmean

from scripts.adept_inventory import fingerprint, normalize
from scripts.reasoning_direct_store import require
from scripts.stress_understanding import tokens, top_occurrences
from scripts.stress_understanding_continuation import changed, choose, preservation, shift


def ranks(values):
    observed = [v for v in values if v is not None]
    require(all(math.isfinite(v) for v in observed), "nonfinite_value")
    ordered = sorted(observed)
    scale = 127 / max(1, len(ordered) - 1)
    scores = {}
    for i, v in enumerate(ordered):
        if v not in scores:
            scores[v] = 128 if len(ordered) == 1 else 1 + round(scale * (2 * i + ordered.count(v) - 1))
    return tuple(None if v is None else scores[v] for v in values)


def combine(*columns):
    return tuple(None if None in row else round(fmean(row)) for row in zip(*columns, strict=True))


def manual(words, spans, front):
    require(1 < len(words) == len(spans) <= 128 and len(front) % 4 == 0, "bad_geometry")
    require(all(len(t) == 42 and all(map(math.isfinite, t)) for t in front), "bad_frames")
    energy, pitch, length, gap = [], [], [], []
    for i, (word, (a, b)) in enumerate(zip(words, spans, strict=True)):
        require(word and 0 <= a < b <= 15 and (not i or a >= spans[i - 1][1]), "bad_span")
        active = [row for k, row in enumerate(front) if a <= (k + 0.5) * 0.02 < b]
        energy.append(max((float(row[32]) for row in active), default=None))
        pitch.append(max((abs(float(row[34])) for row in active if row[36] > 0), default=None))
        length.append(round((b - a) * 1_000_000) / len(word))
        if i:
            gap.append(round((a - spans[i - 1][1]) * 1_000_000))
    duration = ranks(length)
    hand = combine(duration, ranks(energy), tuple(128 if p is None else p for p in ranks(pitch)))
    return hand, duration, ranks(gap)


def profiles(words, spans, front, focus, timing):
    require(len(words) == len(focus) == len(timing), "missing_word")
    top_occurrences(focus)
    top_occurrences(timing)
    require(all((a is None) == (b is None) for a, b in zip(focus, timing)), "unmatched_clock")
    hand, duration, gaps = manual(words, spans, front)
    common = tuple(x if f is not None else None for x, f in zip(hand, focus, strict=True))
    base = {
        "learned": tuple(focus),
        "timing": tuple(timing),
        "explicit": hand,
        "explicit_matched": common,
        "duration": duration,
    }
    cuts = {name: combine(gaps, gaps, ranks(x[:-1])) for name, x in base.items()}
    cuts["gap"] = gaps
    cuts["shift_focus"] = combine(gaps, gaps, shift(ranks(focus[:-1])))
    for view in (base, cuts):
        n = len(view["learned"])
        view.update(shifted=shift(view["learned"]), position=tuple(range(1, n + 1)), constant=(128,) * n)
    return {"tonicity": base, "syntax": cuts}


def edges(words):
    return tuple(pairwise(map(tokens, words)))


def option_order(pair):
    require(len(pair) == 2 and all(isinstance(s, str) and 0 < len(s) <= 2048 for s in pair), "bad_pair")
    pair = tuple(map(normalize, pair))
    if not all(pair) or pair[0] == pair[1]:
        return None
    return tuple(sorted(pair, key=fingerprint))


def evidence(words, options, topic):
    require(len(options) == 2 and topic in ("syntax", "tonicity"), "bad_choice")
    choices = tuple(normalize(s) for s in options)
    if not all(choices) or choices[0] == choices[1]:
        return (0,) * (len(words) - int(topic == "syntax"))
    if topic == "tonicity":
        return changed(words, choices)
    source = edges(words)
    left, right = [preservation(source, edges(option.split())) for option in choices]
    return tuple((b - a) // 2 if abs(b - a) == 2 else 0 for a, b in zip(left, right, strict=True))


def choices(words, options, views):
    result = {}
    for topic, scores in views.items():
        mask = evidence(words, options, topic)
        require(all(len(values) == len(mask) for values in scores.values()), "mask_mismatch")
        result[topic] = {name: choose(mask, values) for name, values in scores.items()}
    first, second = [set(normalize(s).split()) for s in options]
    source = set(words)
    weights = [len(source & s) / max(1, len(source | s)) for s in (first, second)]
    result["text"] = None if weights[0] == weights[1] else int(weights[1] > weights[0])
    result["first"] = 0
    return result


def agreement(a, b, c, d):
    common = [row for row in zip(a, b, c, d, strict=True) if None not in row]
    if len(common) < 2:
        return None
    x, y, u, v = [ranks(row) for row in zip(*common)]
    left = [i - j for i, j in zip(x, y)]
    right = [i - j for i, j in zip(u, v)]
    norm = math.sqrt(sum(t * t for t in left) * sum(t * t for t in right))
    return sum(i * j for i, j in zip(left, right)) / norm if norm else None


def localization(mask, a, b):
    observed = [(m != 0, x, y) for m, x, y in zip(mask, a, b, strict=True) if x is not None and y is not None]
    if not observed:
        return None
    marked, x, y = zip(*observed)
    if all(marked) or not any(marked):
        return None
    delta = [abs(i - j) for i, j in zip(ranks(x), ranks(y))]
    if not sum(delta):
        return None
    return sum(d for d, use in zip(delta, marked) if use) / sum(delta) - sum(marked) / len(marked)
