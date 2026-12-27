from __future__ import annotations

from collections import Counter
from itertools import accumulate

import decode_live_asr_metrics as metrics
from decode_word_note_align import edit_cost, match

from inkling_duplex.speech import RecognizedSpeech

from .pipeline import pronounced


def tail_bounds(a, b, cost, delete):
    i, j = len(a), len(b)
    certain = possible = 0
    while i if delete else j:
        before = cost[i - 1][j] if delete else cost[i][j - 1]
        if cost[i][j] != before + 1:
            break
        diagonal = i and j and cost[i][j] == cost[i - 1][j - 1] + (a[i - 1] != b[j - 1])
        other = (
            (j and cost[i][j] == cost[i][j - 1] + 1) if delete else (i and cost[i][j] == cost[i - 1][j] + 1)
        )
        if certain == possible and not diagonal and not other:
            certain += 1
        possible += 1
        if delete:
            i -= 1
        else:
            j -= 1
    return certain, possible


def edits(reference, hypothesis):
    a, b = reference, hypothesis
    matrix = edit_cost(a, b)
    i, j = len(a), len(b)
    sub = ins = deleted = tail_i = tail_d = 0
    end = True
    while i or j:
        if i and j and matrix[i][j] == matrix[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            sub += int(a[i - 1] != b[j - 1])
            end = False
            i -= 1
            j -= 1
        elif i and matrix[i][j] == matrix[i - 1][j] + 1:
            deleted += 1
            tail_d += int(end)
            i -= 1
        else:
            ins += 1
            tail_i += int(end)
            j -= 1
    minimum_i, maximum_i = tail_bounds(a, b, matrix, False)
    minimum_d, maximum_d = tail_bounds(a, b, matrix, True)
    pairs = dict(match(a, b).pairs)
    last = pairs.get(len(a) - 1)
    return {
        "substitutions": sub,
        "insertions": ins,
        "deletions": deleted,
        "trailing_extra": tail_i,
        "trailing_extra_min": minimum_i,
        "trailing_extra_max": maximum_i,
        "trailing_missing": tail_d,
        "trailing_missing_min": minimum_d,
        "trailing_missing_max": maximum_d,
        "forced_extra_turns": int(minimum_i > 0),
        "forced_missing_turns": int(minimum_d > 0),
        "last_word_retained": int(last is not None),
        "last_word_ends_transcript": int(last is not None and last == len(b) - 1),
    }


def verify_edits(counts, details):
    ins = details["insertions"]
    drop = details["deletions"]
    if (
        any(type(v) is not int or v < 0 for v in details.values())
        or counts["hyp"] - counts["ref"] != ins - drop
        or details["substitutions"] + ins + drop != counts["edits"]
        or not details["last_word_ends_transcript"] <= details["last_word_retained"] <= 1
        or (details["trailing_extra"] and details["trailing_missing"])
    ):
        raise ValueError("Edit accounting changed")
    for kind, n, total in (("extra", ins, counts["hyp"]), ("missing", drop, counts["ref"])):
        k = "trailing_" + kind
        if (
            not details[k + "_min"] <= details[k] <= n
            or not details[k] <= details[k + "_max"] <= total
            or details["forced_" + kind + "_turns"] != int(details[k + "_min"] > 0)
        ):
            raise ValueError("Invalid trailing edit bounds")


def character_clock(text, seconds):
    plan = pronounced(text)
    if plan is None:
        return RecognizedSpeech(text, ())
    prefixes = list(accumulate(map(len, plan.labels), initial=0))
    stops = [0.0, *[seconds * prefixes[k] / prefixes[-1] for k in plan.ends]]
    return RecognizedSpeech(text, tuple(zip(plan.surfaces, stops[:-1], stops[1:], strict=True)))


def score(row, speech):
    counts = metrics.score(row, speech)
    ref = [metrics.tokens(w)[0] for w, _, _ in row["words"]]
    errors = edits(ref, metrics.tokens(speech.text))
    verify_edits(counts, errors)
    return counts, errors


def reference_positions(row, speech):
    ref = [metrics.tokens(w)[0] for w, _, _ in row["words"]]
    pairs = match(ref, metrics.tokens(speech.text)).pairs
    spans = [(a, b) for w, a, b in speech.words for _ in metrics.tokens(w)]
    extent = row["stop"] - row["start"]
    tol = metrics.SPEC["score"]["edge_ms"] * metrics.SR / 1000 + 0.5
    short = metrics.SPEC["score"]["short_ms"] * metrics.SR / 1000
    indices = {
        "short": sum(1 << i for i, (_, a, b) in enumerate(row["words"]) if b - a <= short),
        "fillers": sum(1 << i for i, w in enumerate(ref) if w in metrics.panel.FILLERS),
        "matched": sum(1 << i for i, _ in pairs),
        "alignment_count": 0,
        "both": 0,
    }
    if spans:
        for i, j in pairs:
            a, b = (x * metrics.SR for x in spans[j])
            if not 0 <= a < b <= extent + 0.5:
                continue
            indices["alignment_count"] |= 1 << i
            _, first, last = row["words"][i]
            if max(abs(a - first), abs(b - last)) <= tol:
                indices["both"] |= 1 << i
    return indices


def verify_positions(c, at):
    if (
        set(at) != {"short", "fillers", "matched", "alignment_count", "both"}
        or any(
            type(bits) is not int or bits < 0 or bits.bit_length() > c["ref"] or bits.bit_count() != c[k]
            for k, bits in at.items()
        )
        or at["alignment_count"] & ~at["matched"]
        or at["both"] & ~at["alignment_count"]
        or (at["matched"] & at["short"]).bit_count() != c["short_hits"]
        or (at["matched"] & at["fillers"]).bit_count() != c["filler_hits"]
    ):
        raise ValueError("Inconsistent reference positions")


def common_words(baseline, candidate):
    counts = Counter()
    for first, second in zip(baseline, candidate, strict=True):
        a, b = first["positions"], second["positions"]
        if (
            first["id"] != second["id"]
            or first["counts"]["ref"] != second["counts"]["ref"]
            or a["short"] != b["short"]
            or a["fillers"] != b["fillers"]
        ):
            raise ValueError("Different word references")
        shared = a["matched"] & b["matched"]
        clocked = a["alignment_count"] & b["alignment_count"]
        gained = b["matched"] & ~a["matched"]
        lost = a["matched"] & ~b["matched"]
        counts.update(
            reference=first["counts"]["ref"],
            matched_by_both=shared.bit_count(),
            timed_by_both=clocked.bit_count(),
            baseline_edge_on_shared=(shared & a["both"]).bit_count(),
            candidate_edge_on_shared=(shared & b["both"]).bit_count(),
            baseline_edge_on_timed=(clocked & a["both"]).bit_count(),
            candidate_edge_on_timed=(clocked & b["both"]).bit_count(),
            paired_edge_hits=(a["both"] & b["both"]).bit_count(),
            gained=gained.bit_count(),
            lost=lost.bit_count(),
            gained_short=(gained & a["short"]).bit_count(),
            lost_short=(lost & a["short"]).bit_count(),
            gained_fillers=(gained & a["fillers"]).bit_count(),
            lost_fillers=(lost & a["fillers"]).bit_count(),
        )
    return dict(counts)
