from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from decode_word_note_align import match
from decode_word_note_panel import SPEC, signature

from adaptive_s2s.note_highlights import positions
from adaptive_s2s.word_focus import phrases

IVIE = SPEC["ivie"]


def boundary_errors(reference, arms, duration):
    raw = arms["whisper"].words
    mapping = match([w[0] for w in reference], [w.text for w in raw])
    errors, valid = {}, {}
    for name, transcript in arms.items():
        estimates, present = [], []
        for ref, hyp in mapping.pairs:
            word = transcript.words[hyp]
            _, start, end = reference[ref]
            present.append(0 <= word.start < word.end <= duration + 1e-8)
            estimates.append([abs(word.start - start) * 1000, abs(word.end - end) * 1000])
        errors[name] = np.asarray(estimates, dtype=float).reshape(-1, 2)
        valid[name] = np.asarray(present, dtype=bool)
    return {
        "pairs": mapping.counts(),
        "duration": duration,
        "reference": len(reference),
        "observed": len(raw),
        "errors": errors,
        "valid": valid,
    }


def average_precision(y, scores):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if (
        y.shape != scores.shape
        or y.ndim != 1
        or not np.isfinite(scores).all()
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Invalid complete word rankings")
    if not 0 < y.sum() < len(y):
        return None
    order = np.argsort(-scores, kind="stable")
    last = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    counts = np.cumsum(y[order])[last]
    return float(np.diff(np.r_[0, counts]) @ (counts / (last + 1)) / counts[-1])


def concordance(y, scores, width):
    y = np.asarray(y, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    width = np.asarray(width)
    cases = y[:, None] & ~y[None, :] & (width[:, None] == width[None, :])
    delta = (scores[:, None] - scores[None, :])[cases]
    return {"pairs": int(delta.size), "wins": int((delta > 0).sum()), "ties": int((delta == 0).sum())}


@dataclass(frozen=True)
class FixedClock:
    p: np.ndarray
    annotation: tuple[float, float]
    indices: np.ndarray
    width: np.ndarray
    center: tuple[tuple[int, ...], ...]
    span: tuple[tuple[int, ...], ...]
    ledger: dict

    def labels(self, kind):
        assigned = getattr(self, kind)
        return np.array([bool(assigned[i]) for i in self.indices], dtype=int)


def assign(clock, marks, surfaces):
    pairs = match([r[0] for r in clock], surfaces)
    starts, ends = np.array([(a, b) for _, a, b in clock], dtype=np.int64).T
    if (starts < 0).any() or (starts >= ends).any() or (starts[1:] < ends[:-1]).any():
        raise ValueError("Expected disjoint nonempty clock words")
    ns = 10**9
    p = np.array(marks["P"], dtype=float)
    points = np.concatenate([np.asarray(values, dtype=float) for values in marks.values()])
    if not len(p) or not np.isfinite(points).all() or points.min() < 0 or points.min() >= points.max():
        raise ValueError("Incomplete annotation")
    begin, stop = float(points.min()), float(points.max())
    left = starts * 20_000_000
    right = ends * 20_000_000
    centers = (right + left) // 2
    active = (right > round(begin * ns)) & (left <= round(stop * ns))
    owner = {r: h for r, h in pairs.pairs if active[r]}
    width = np.full(len(surfaces), -1, dtype=int)
    for r, h in owner.items():
        width[h] = ends[r] - starts[r]
    tables = {k: [[] for _ in surfaces] for k in ("center", "span")}
    counts = {k: Counter() for k in tables}
    for tag, t in enumerate(np.rint(p * ns).astype(np.int64)):
        distances = np.abs(centers - t)
        choices = {
            "center": np.flatnonzero(
                (distances == distances.min()) & (distances <= IVIE["radius_ms"] * 10**6)
            ),
            "span": np.flatnonzero((left <= t) & (t < right)),
        }
        for key, ids in choices.items():
            if not len(ids):
                cause = "unassigned"
            elif len(ids) > 1:
                cause = "time_tie"
            else:
                i = ids[0]
                cause = pairs.reference[i] if active[i] else "inactive"
                if i in owner:
                    tables[key][owner[i]].append(tag)
            counts[key][cause] += 1
    indices = np.flatnonzero(width > 0)
    ledger = {
        "pairs": pairs.counts(),
        "clock_words": len(clock),
        "whisper_words": len(surfaces),
        "scored": len(indices),
        "matched_outside": len(pairs.pairs) - len(owner),
        "marks": len(p),
        "assignment": {k: dict(v) for k, v in counts.items()},
        "positives": {k: sum(bool(row) for row in t) for k, t in tables.items()},
        "label_signature": signature([indices.tolist(), tables]),
    }
    for array in (p, indices, width):
        array.flags.writeable = False
    return FixedClock(
        p,
        (begin, stop),
        indices,
        width,
        tuple(map(tuple, tables["center"])),
        tuple(map(tuple, tables["span"])),
        ledger,
    )


def acoustic_scores(note):
    return np.array([w.get("focus_id", 0) for w in note["words"]], dtype=float)


def rankings(note, timing, labels):
    sounds = acoustic_scores(note)
    rotated = sounds.copy()
    words = note["words"]
    stop = 0.08 * (int(note["audio_ms"] // 80) - note["delay_ms"] // 80)
    for ids, _, _ in phrases(words, stop):
        rotated[ids] = sounds[ids[1:] + ids[:1]]
    scores = {
        "acoustic": sounds,
        "timing": acoustic_scores(timing),
        "rotated": rotated,
        "duration": np.array([x["end"] - x["start"] for x in words]),
        "fixed_clock_duration": labels.width,
        "prevalence": np.zeros(len(words)),
    }
    if not all(len(v) == len(labels.width) for v in scores.values()):
        raise ValueError("Ranking words changed")
    ids = labels.indices
    results = {}
    for key in ("center", "span"):
        truth = labels.labels(key)
        results[key] = {
            "ap": {name: average_precision(truth, pred[ids]) for name, pred in scores.items()},
            "matched_duration": {
                name: concordance(truth, scores[name][ids], labels.width[ids])
                for name in ("acoustic", "timing")
            },
        }
    return results


def occupied(intervals, start, end):
    total = 0.0
    cursor = start
    for a, b in sorted(intervals):
        total += max(0.0, min(end, b) - max(a, cursor))
        cursor = max(b, cursor)
    return total


def calls(note, chosen, labels):
    if len(chosen) != len(set(chosen)):
        raise ValueError("A word can be highlighted only once")
    spans = [(note["words"][i]["start"], note["words"][i]["end"]) for i in chosen]
    near = IVIE["near_ms"] / 1000
    covered = np.zeros(len(labels.p), dtype=bool)
    hits = near_hits = 0
    for a, b in spans:
        inside = (a <= labels.p) & (labels.p < b)
        covered |= inside
        hits += int(inside.any())
        near_hits += int(((a - near <= labels.p) & (labels.p < b + near)).any())
    result = {
        "calls": len(chosen),
        "scored_calls": int((labels.width[chosen] > 0).sum()),
        "hits": hits,
        "near_hits": near_hits,
        "marks": int(covered.sum()),
        "called_seconds": sum(b - a for a, b in spans),
        "annotated_seconds": occupied(spans, *labels.annotation),
    }
    for key in ("center", "span"):
        assigned = getattr(labels, key)
        result[key + "_hits"] = sum(bool(assigned[i]) for i in chosen)
        result[key + "_marks"] = sum(len(assigned[i]) for i in chosen)
    return result


def postpack(note, timing, labels, threshold):
    if any(
        (a["text"], a["start"], a["end"], a["prob"]) != (b["text"], b["start"], b["end"], b["prob"])
        for a, b in zip(note["words"], timing["words"], strict=True)
    ):
        raise ValueError("Timing-only packet changes the clock")
    local = list(positions(note, threshold))
    scores = acoustic_scores(timing)
    duration = [w["end"] - w["start"] for w in note["words"]]
    plans = {
        "acoustic": [p.index for p in local],
        "timing_same_phrase": [max(p.members, key=scores.__getitem__) for p in local],
        "longest_same_phrase": [max(p.members, key=duration.__getitem__) for p in local],
        "rotated_same_phrase": [p.members[(p.members.index(p.index) + 1) % len(p.members)] for p in local],
        "timing_own_uncalibrated_gate": [p.index for p in positions(timing, threshold)],
    }
    return {k: calls(note, indices, labels) for k, indices in plans.items()}


def evaluate(note, timing, labels):
    return {
        "scored_focus": int((acoustic_scores(note)[labels.indices] > 0).sum()),
        "ranking": rankings(note, timing, labels),
        "profiles": {
            name: postpack(note, timing, labels, threshold) for name, threshold in IVIE["thresholds"].items()
        },
    }
