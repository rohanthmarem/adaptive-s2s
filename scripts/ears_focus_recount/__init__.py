from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from adaptive_s2s.focus_cue import peak
from scripts.ears_focus_data import TERMINAL
from scripts.ears_focus_decode import ROLES
from scripts.ears_focus_language import locate, quoted, recover_span

NAMED = {"emphasis_clip", "stressed_word"}
LANGUAGE = {"focus_fit", "focus_fit_context", "correction_slot"}
GATES = {"expanded": 51, "conservative": 83}
EFFECTS = (
    ("primary", "baseline"), ("primary", "acoustic"), ("primary", "matched_timing"),
    ("primary", "shifted"), ("primary", "lexical"), ("primary", "shuffled"),
    ("gamma", "timing"), ("tick_primary", "tick_matched_timing"), ("tick_primary", "primary"),
)


@dataclass(frozen=True)
class Location:
    kind: str
    complete: bool
    represented: tuple[bool, ...] = ()


def location(query, clips):
    words = [tuple(c.get("words", ())) for c in clips]
    if query.task == "emphasis_clip":
        if len(words) != 2:
            return Location("missing_pair", False)
        target = quoted(query.question)
        spans = [locate(part, target) for part in words]
        if all(spans):
            exact = all(s[2] == 1. for s in spans)
            return Location("both_exact" if exact else "both_approximate", True)
        if any(spans):
            i = 0 if spans[0] else 1
            if recover_span(words[i], words[1 - i], spans[i]):
                return Location("transferred", True)
            return Location("one_unresolved", False)
        return Location("neither", False)
    if query.task == "stressed_word":
        spans = [locate(words[0] if words else (), quoted(option)) for option in query.options]
        found = tuple(s is not None for s in spans)
        if not all(found):
            return Location("partial" if any(found) else "none", False, found)
        ordered = sorted(spans)
        if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
            return Location("overlap", False, found)
        exact = all(s[2] == 1. for s in spans)
        return Location("all_exact" if exact else "all_approximate", True, found)
    return Location("not_named", True)


def min_gap(clips, count, key):
    if len(clips) != count:
        return None
    gaps = []
    for clip in clips:
        values = clip.get(key, ())
        top = peak(values)
        if not top or not all(values):
            return None
        gaps.append(top[1])
    return min(gaps)


@dataclass(frozen=True)
class Observation:
    task: str
    options: int
    cluster: int
    single_source: bool
    match: Location
    gap: int | None
    tick_gap: int | None
    correct: dict[str, bool]
    fallback: dict[str, str | None]
    represented: bool | None


def observation(query, cluster, answer, decisions, heard, projected):
    if type(answer) is not int or not 0 <= answer < len(query.options) or set(decisions) != set(ROLES):
        raise ValueError("Invalid ordered response or target")
    state = location(query, heard)
    return Observation(
        query.task, len(query.options), cluster, len(query.sources) == 1, state,
        min_gap(projected, query.count, "gamma"), min_gap(projected, query.count, "tick_gamma"),
        {r: decisions[r]["index"] == answer for r in ROLES},
        {r: decisions[r]["fallback"] for r in ROLES},
        state.represented[answer] if state.represented else None,
    )


def groups(rows):
    names = {}
    return np.asarray([names.setdefault(q.cluster, len(names)) for q in rows])


def intervals(group, changes, ci):
    n = int(group.max()) + 1
    if n < 2:
        return [None] * changes.shape[1]
    sizes = np.bincount(group)
    sums = np.zeros((n, changes.shape[1]), dtype=np.float64)
    np.add.at(sums, group, changes)
    rng = np.random.default_rng(ci["seed"])
    out = np.empty((ci["draws"], changes.shape[1]))
    for start in range(0, len(out), 128):
        block = out[start:start + 128]
        sample = rng.integers(n, size=(len(block), n))
        sample += n * np.arange(len(block))[:, None]
        counts = np.bincount(sample.ravel(), minlength=len(block) * n).reshape(len(block), n)
        block[:] = (counts @ sums) / (counts @ sizes)[:, None]
    return np.percentile(out, ci["percentiles"], axis=0).T.tolist()


def counts(rows, role):
    total = len(rows)
    correct = sum(r.correct[role] for r in rows)
    imputed = [r for r in rows if r.fallback[role]]
    imputed_correct = sum(r.correct[role] for r in imputed)
    return {
        "n": total, "correct": correct, "accuracy": correct / total if total else None,
        "fallback": len(imputed), "fallback_correct": imputed_correct,
        "uniform_sensitivity": ((correct - imputed_correct + sum(1 / r.options for r in imputed)) / total
                                if total else None),
    }


def cohort(rows, ci=None):
    rows = list(rows)
    result = {"n": len(rows), "clusters": len({r.cluster for r in rows}),
              "arms": {r: counts(rows, r) for r in ROLES}}
    if not rows:
        return result
    result["chance"] = sum(1 / r.options for r in rows) / len(rows)
    changes = np.asarray([[int(q.correct[a]) - int(q.correct[b]) for a, b in EFFECTS] for q in rows])
    bounds = intervals(groups(rows), changes, ci) if ci else [None] * len(EFFECTS)
    result["paired"] = {
        f"{a}_minus_{b}": {"wins": int((delta > 0).sum()), "losses": int((delta < 0).sum()),
                           "delta": float(delta.mean()), "ci95": interval}
        for (a, b), delta, interval in zip(EFFECTS, changes.T, bounds, strict=True)
    }
    return result


def bottleneck(rows):
    rows = list(rows)
    if not rows or any(q.task not in NAMED for q in rows):
        raise ValueError("Expected named questions")
    failures = [q for q in rows if not q.correct["primary"]]
    unresolved = [q for q in rows if not q.match.complete]
    resolved_errors = sum(q.match.complete for q in failures)
    missing_errors = len(failures) - resolved_errors
    return {
        "n": len(rows), "errors": len(failures), "complete": len(rows) - len(unresolved),
        "location_counts": dict(Counter(q.match.kind for q in rows)),
        "errors_after_complete_location": resolved_errors,
        "errors_on_incomplete_location": missing_errors,
        "errors_on_complete_without_fallback": sum(q.match.complete and not q.fallback["primary"] for q in failures),
        "errors_on_incomplete_with_fallback": sum(not q.match.complete and bool(q.fallback["primary"]) for q in failures),
        "max_gain_repairing_incomplete_rows_only": missing_errors / len(rows),
        "max_gain_repairing_complete_rows_only": resolved_errors / len(rows),
        "correct_option_not_located": sum(q.represented is False for q in rows),
        "errors_correct_option_not_located": sum(q.represented is False for q in failures),
        "correct_option_missing_nonempty_partial": sum(q.represented is False and q.match.kind == "partial" for q in rows),
    }


def abstention(rows, cut, tick=False):
    if not rows or any(r.task in TERMINAL for r in rows):
        raise ValueError("Expected focus questions")
    reference = "tick_primary" if tick else "primary"
    accepted, withheld = [], []
    reasons = Counter()
    for q in rows:
        gap = q.tick_gap if tick else q.gap
        if gap is None:
            reason = "no_complete_code"
        elif gap <= cut:
            reason = "low_gap"
        elif not q.match.complete:
            reason = "unresolved_location"
        elif q.fallback[reference]:
            reason = "unavailable_decision"
        else:
            accepted.append(q)
            continue
        reasons[reason] += 1
        withheld.append(q)
    n = len(rows)
    uniform = sum(1 / q.options for q in withheld)
    result = {"n": n, "answered": len(accepted), "no_answer": len(withheld), "no_answer_rate": len(withheld) / n,
              "reasons": dict(reasons), "gate_role": reference, "exclusive_gap": cut, "arms": {}}
    for r in ROLES:
        hits = sum(q.correct[r] for q in accepted)
        original = sum(q.correct[r] for q in withheld)
        result["arms"][r] = {
            "answered_correct": hits, "answered_wrong": len(accepted) - hits,
            "withheld_previously_correct": original, "withheld_previously_wrong": len(withheld) - original,
            "frozen_accuracy": (hits + original) / n, "retained_hits_per_question": hits / n,
            "uniform_if_withheld": (hits + uniform) / n,
        }
    return result


def recount(rows, ci):
    word = [q for q in rows if q.task not in TERMINAL]
    named = [q for q in rows if q.task in NAMED]
    pair = [q for q in rows if q.task == "emphasis_clip"]
    stress = [q for q in rows if q.task == "stressed_word"]
    language = [q for q in rows if q.task in LANGUAGE]
    single = [q for q in word if q.task != "emphasis_clip"]
    scopes = {"focus": word, "language": language, "named": named, "pair": pair, "stress": stress, "single": single}
    subsets = {name: cohort(group, ci) for name, group in scopes.items()}
    core = ("primary", "baseline", "acoustic", "shifted", "gamma", "timing", "matched_timing",
            "tick_primary", "tick_matched_timing")
    for name in ("named", "pair", "stress"):
        group = scopes[name]
        subsets[name + "_located"] = cohort((q for q in group if q.match.complete), ci)
        subsets[name + "_incomplete"] = cohort((q for q in group if not q.match.complete), ci)
        subsets[name + "_exact"] = cohort((q for q in group if q.match.kind in {"both_exact", "all_exact"}), ci)
        subsets[name + "_common_cues"] = cohort(
            (q for q in group if q.match.complete and all(not q.fallback[r] for r in core)), ci)
    for name in ("pair", "stress"):
        for kind in sorted({q.match.kind for q in scopes[name]}):
            subsets[name + "_" + kind] = cohort(q for q in scopes[name] if q.match.kind == kind)
    for shape, indicator in (("joined", True), ("separate", False)):
        subset = [q for q in pair if q.single_source == indicator]
        subsets["pair_" + shape] = cohort(subset)
        subsets["pair_" + shape + "_located"] = cohort(q for q in subset if q.match.complete)
    for task in sorted(LANGUAGE):
        subsets[task] = cohort(q for q in language if q.task == task)
    return {
        "all": cohort(rows),
        "subsets": subsets,
        "locations_needing_repair": {name: bottleneck(scopes[name]) for name in ("named", "pair", "stress")},
        "no_answer": {
            name: {key: abstention(group, cut, tick=tick) for variant, cut in GATES.items()
                   for tick, key in ((False, variant), (True, "tick_" + variant))}
            for name, group in scopes.items()
        },
    }
