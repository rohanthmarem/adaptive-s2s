from __future__ import annotations

import hashlib
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import accumulate, pairwise

RATE = 16000
FRAME = 512
KINDS = ("long", "regular", "brief")
FILLED = frozenset(("uh", "um", "er", "erm"))


def digest(value):
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def describe(cuts, events, file_id, site, corpus):
    starts = [a for a, *_ in events]
    ends = [0, *accumulate((b for _, b, *_ in events), max)]
    for row in cuts:
        words = row["words"]
        left, right = row["start"], row["stop"]
        first = left + words[0][1]
        gaps = [b[1] - a[2] for a, b in pairwise(words)]
        quiet = first - ends[bisect_left(starts, first)]
        if (
            words[0][1] != 12 * FRAME or quiet < 12 * FRAME
            or not 32 * FRAME <= right - left - words[-1][2] < 33 * FRAME
            or any(not 0 <= g < 16 * FRAME for g in gaps)
            or (right - left) % FRAME
        ):
            raise ValueError("Changed source cut or annotation margins")
        yield {
            "id": row["id"], "recording": file_id, "site": site, "kind": row["kind"],
            "actor": digest([corpus, row["speaker"]]), "start": left, "stop": right,
            "lexical": digest([w.replace("-", "").replace("'", "") for w, _, _ in words]),
            "words": len(words), "fillers": sum(w in FILLED for w, _, _ in words),
            "short_words": sum(b - a <= 2560 for _, a, b in words),
            "speech_span": words[-1][2] - words[0][1], "preceding_gap": quiet,
            "internal_pauses": sum(g >= 8 * FRAME for g in gaps),
        }


def unique(rows):
    chosen = {}
    for row in sorted(rows, key=lambda r: r["id"]):
        cut = row["recording"], row["start"], row["stop"]
        if cut in chosen:
            if any(row[k] != chosen[cut][k] for k in ("lexical", "actor", "kind")):
                raise ValueError("Conflicting annotation for a repeated source interval")
            continue
        chosen[cut] = row
    return list(chosen.values())


def overlap_count(rows):
    events = defaultdict(list)
    for row in rows:
        events[row["recording"]].extend([(row["start"], 1), (row["stop"], -1)])
    pairs = 0
    for stream in events.values():
        active = 0
        for _, change in sorted(stream):
            if change == 1:
                pairs += active
            active += change
    return pairs


def best_intervals(rows, priority=KINDS):
    by_source = defaultdict(list)
    for r in rows:
        by_source[r["recording"]].append(r)
    result = []
    for name in sorted(by_source):
        pool = sorted(by_source[name], key=lambda r: (r["stop"], r["start"], r["id"]))
        stops = [r["stop"] for r in pool]
        best = [((0,) * (len(priority) + 1), ())]
        for i, r in enumerate(pool):
            if r["start"] >= r["stop"]:
                raise ValueError("Empty interval")
            previous = bisect_right(stops, r["start"], hi=i)
            counts, indices = best[previous]
            taken = tuple(counts[j] + int(r["kind"] == k) for j, k in enumerate(priority))
            score = (*taken, counts[-1] + 1)
            best.append((score, indices + (i,)) if score > best[-1][0] else best[-1])
        result.extend(pool[j] for j in best[-1][1])
    if overlap_count(result):
        raise ValueError("Interval scheduling returned repeated audio")
    return result


def cover(rows, per_kind):
    slots = [k for k in KINDS for _ in range(per_kind)]
    options = {k: [r for r in rows if r["kind"] == k] for k in KINDS}
    if any(len(v) < per_kind for v in options.values()):
        return None
    actors = {k: sorted({r["actor"] for r in choices}) for k, choices in options.items()}
    owner = {}

    def match(slot, seen):
        for actor in actors[slots[slot]]:
            if actor in seen:
                continue
            seen.add(actor)
            if actor not in owner or match(owner[actor], seen):
                owner[actor] = slot
                return True
        return False

    for i in range(len(slots)):
        match(i, set())
    held = {slot: person for person, slot in owner.items()}
    result = []
    usage, meetings, texts = Counter(), Counter(), Counter()
    for i in sorted(range(len(slots)), key=lambda n: (n not in held, n)):
        choices = options[slots[i]]
        pool = [r for r in choices if i not in held or r["actor"] == held[i]]
        row = min(pool, key=lambda r: (
            usage[r["actor"]], texts[r["lexical"]], meetings[r["recording"]],
            r["preceding_gap"] < 19 * FRAME, r["id"]
        ))
        choices.remove(row)
        result.append(row)
        usage[row["actor"]] += 1
        meetings[row["recording"]] += 1
        texts[row["lexical"]] += 1
    if len(usage) != len(owner) or overlap_count(result) or len({r["id"] for r in result}) != len(slots):
        raise ValueError("Invalid speaker coverage witness")
    return result


def counts(rows):
    actors = Counter(r["actor"] for r in rows)
    files = Counter(r["recording"] for r in rows)
    return {
        "windows": len(rows), "speakers": len(actors), "recordings": len(files),
        "max_per_speaker": max(actors.values(), default=0), "max_per_recording": max(files.values(), default=0),
        "distinct_normalized_texts": len({r["lexical"] for r in rows}),
        "by_site": dict(Counter(r["site"] for r in rows)),
        "input_s": sum(r["stop"] - r["start"] for r in rows) / RATE,
        "speech_span_s": sum(r["speech_span"] for r in rows) / RATE,
        "min_span_s": min((r["speech_span"] / RATE for r in rows), default=None),
        "max_span_s": max((r["speech_span"] / RATE for r in rows), default=None),
        "at_least_608ms_before": sum(r["preceding_gap"] >= 19 * FRAME for r in rows),
        "words": sum(r["words"] for r in rows), "short_words": sum(r["short_words"] for r in rows),
        "fillers": sum(r["fillers"] for r in rows),
        "windows_with_internal_pause": sum(r["internal_pauses"] > 0 for r in rows),
        "internal_pauses": sum(r["internal_pauses"] for r in rows),
    }


def summarize(rows):
    return {
        "all": counts(rows), "by_length": {k: counts([r for r in rows if r["kind"] == k]) for k in KINDS},
        "overlap_pairs": overlap_count(rows), "ids_sha256": digest(sorted(r["id"] for r in rows)),
    }


def capacity(rows, per_kind):
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected unique candidate identifiers")
    simultaneous = best_intervals(rows)
    witness = cover(simultaneous, per_kind)
    return {
        "raw": summarize(rows), "maximum_total": len(best_intervals(rows, ())),
        "independent_maxima": {k: len(best_intervals([r for r in rows if r["kind"] == k])) for k in KINDS},
        "long_first": summarize(simultaneous), "witness": None if witness is None else summarize(witness),
    }, witness


def census(rows, per_kind):
    deduped = unique(rows)
    report = {"duplicate_intervals": len(rows) - len(deduped), "unique_intervals": len(deduped)}
    witnesses = {}
    for tag, n in (("original", 12), ("gap512", 16), ("gap608", 19)):
        pool = [r for r in deduped if r["preceding_gap"] >= n * FRAME]
        report[tag], witnesses[tag] = capacity(pool, per_kind)
    return report, witnesses
