from __future__ import annotations

from collections import Counter
from time import perf_counter_ns

import numpy as np
from rapidfuzz.distance import Levenshtein

from scripts.ears_locator.corpus import references, search
from scripts.ears_locator.search import ARMS, N_DURATION, N_TEXT, Term, at_time, fit, select, timing

LIMITS = {"precision": .90, "near_fpr": .12, "random_fpr": .03, "accepted": 30}
RESCUE = {"precision": .80, "near_fpr": .05, "random_fpr": .02, "accepted": 15}


def learn(records, trials):
    inputs, labels = [], []
    for row, cached in records:
        engine = search(cached, trials.pronounce)
        for _, target, reference in trials.queries(row):
            x = engine.candidates(target)
            if not x:
                continue
            positive = set()
            for ref in reference:
                quality = [timing(s.times, [ref]) for s in engine.bank]
                matches = [i for i, r in enumerate(quality) if r["hit"]]
                if matches:
                    positive.add(max(matches, key=lambda i: (quality[i]["iou"], -quality[i]["center_ms"])))
            inputs.append(np.asarray(x, dtype=np.float64))
            labels.extend(i in positive for i in range(len(x)))
    x = np.concatenate(inputs)
    return {"text": fit(x, labels, N_TEXT), "duration": fit(x, labels, N_DURATION),
            "checked": fit(x, labels, x.shape[1]),
            "candidates": len(x), "positive": sum(labels)}


def assess(span, intervals, refs):
    if span is None:
        return None
    result = {"score": span[2], "hit": False}
    if refs:
        result.update(timing(at_time(span, intervals), refs))
    return result


def retrieve(records, trials, models):
    output = []
    setup_ms = []
    for row, cached in records:
        start = perf_counter_ns()
        engine = search(cached, trials.pronounce)
        setup_ms.append((perf_counter_ns() - start) / 1e6)
        phrases = references(row)
        phones = {q: Term.build(q, trials.pronounce).phones for q in phrases}
        for kind, query, reference in trials.queries(row):
            start = perf_counter_ns()
            raw = engine.proposals(query, models)
            elapsed = (perf_counter_ns() - start) / 1e6
            results = {name: assess(span, engine.spans, reference) for name, span in raw.items()}
            target = Term.build(query, trials.pronounce).phones
            proximity = max(Levenshtein.normalized_similarity(target, p) for p in phones.values())
            output.append({"kind": kind, "words": len(query), "team": row["team"], "query_ms": elapsed,
                           "nearest_reference": proximity, "candidates": results})
    return output, setup_ms


def asr_errors(records):
    counts = Counter()
    for row, cached in records:
        counts["words"] += len(row["words"])
        counts["empty_turns"] += not cached["words"]
        counts.update(op.tag for op in Levenshtein.editops(row["words"], cached["words"]))
    edits = sum(counts[k] for k in ("delete", "insert", "replace"))
    return {**counts, "word_error_rate": edits / counts["words"]}


def quantiles(data):
    if not data:
        return None
    return {"n": len(data), "mean": float(np.mean(data)), "p50": float(np.median(data)),
            "p90": float(np.quantile(data, .9)), "p95": float(np.quantile(data, .95))}


def ratio(a, b):
    return a / b if b else None


def summary(rows, predictions, detailed=False):
    count = Counter(row["kind"] for row in rows)
    admitted = Counter(r["kind"] for r, p in zip(rows, predictions, strict=True) if p is not None)
    correct = sum(bool(p and p["hit"]) for p in predictions)
    accepted = admitted.total()
    positive = count["present"]
    near = count["near"] + count["homophone"]
    false_near = admitted["near"] + admitted["homophone"]
    stats = {
        "queries": len(rows), "positive": positive, "negative": len(rows) - positive,
        "accepted": accepted, "present_accepted": admitted["present"], "correct": correct,
        "wrong_location": admitted["present"] - correct, "missed": positive - admitted["present"],
        "precision": ratio(correct, accepted), "recall": ratio(correct, positive),
        "near_n": near, "near_accepted": false_near, "near_fpr": ratio(false_near, near),
        "random_n": count["random"], "random_accepted": admitted["random"],
        "random_fpr": ratio(admitted["random"], count["random"]),
        "homophone_n": count["homophone"], "homophone_accepted": admitted["homophone"],
        "f_half": ratio(5 * correct, 4 * accepted + positive),
    }
    if detailed:
        actual = [p for p in predictions if p is not None and "iou" in p]
        edges = [p[key] for p in actual for key in ("start_ms", "end_ms")]
        hard = [i for i, r in enumerate(rows) if r["kind"] != "present" and r.get("nearest_reference", 0.) >= 2 / 3]
        false = sum(predictions[i] is not None for i in hard)
        stats.update({"closest_absent_n": len(hard), "closest_absent_accepted": false,
                      "closest_absent_fpr": ratio(false, len(hard)),
                      "center_ms": quantiles([p["center_ms"] for p in actual]),
                      "edges_ms": quantiles(edges), "iou": quantiles([p["iou"] for p in actual]),
                      "both_edges_within_80ms": sum(max(p["start_ms"], p["end_ms"]) <= 80 for p in actual)})
    return stats


def acceptable(stats, limits):
    return (stats["near_n"] > 0 and stats["random_n"] > 0 and stats["accepted"] >= limits["accepted"]
            and stats["precision"] >= limits["precision"]
            and stats["near_fpr"] <= limits["near_fpr"] and stats["random_fpr"] <= limits["random_fpr"])


def choose(rows, arm, limits=LIMITS):
    proposals = [r["candidates"][arm] for r in rows]
    choices = []
    for step in range(101):
        cut = step / 100
        votes = [p if p and p["score"] >= cut else None for p in proposals]
        stats = summary(rows, votes)
        ok = acceptable(stats, limits)
        rank = (ok, stats["recall"] if ok else stats["f_half"], stats["precision"] or 0., -cut)
        choices.append((rank, cut, stats))
    rank, cut, stats = max(choices)
    return {"qualified": rank[0], "cut": cut, "calibration": stats}


def rescue(rows):
    rejects = [r for r in rows if r["candidates"]["current"] is None]
    selection = choose(rejects, "checked", RESCUE)
    if not selection["qualified"]:
        return {"qualified": False, "cut": 1.01, "calibration": summary(rejects, [None] * len(rejects))}
    return selection


def paired(rows, votes, left, right):
    delta = []
    teams = {}
    common = []
    marginal = []
    for i, row in enumerate(rows):
        a, b = votes[left][i], votes[right][i]
        if row["kind"] == "present":
            change = int(bool(a and a["hit"])) - int(bool(b and b["hit"]))
            delta.append(change)
            teams.setdefault(row["team"], []).append(change)
            if a and b:
                common.append(i)
        if a and not b:
            marginal.append(i)
    rng = np.random.default_rng(12271110)
    samples = rng.integers(len(teams), size=(10000, len(teams)))
    num = np.asarray([sum(t) for t in teams.values()])[samples].sum(axis=1)
    den = np.asarray([len(t) for t in teams.values()])[samples].sum(axis=1)
    return {
        "teams": len(teams), "improved": delta.count(1), "lost": delta.count(-1),
        "recall_delta": float(np.mean(delta)), "cluster_ci95": np.percentile(num / den, [2.5, 97.5]).tolist(),
        "common_accepted_positive": {
            arm: summary([rows[i] for i in common], [votes[arm][i] for i in common], True) for arm in (left, right)
        },
        "added": summary([rows[i] for i in marginal], [votes[left][i] for i in marginal], True),
    }


def evaluation(rows, setup_ms, thresholds):
    votes = {arm: [] for arm in ARMS}
    for r in rows:
        accepted = select(r["candidates"], thresholds, score=lambda p: p["score"])
        for arm in ARMS:
            votes[arm].append(accepted[arm])
    masks = {
        "all": range(len(rows)),
        "one_word": [i for i, r in enumerate(rows) if r["words"] == 1],
        "two_words": [i for i, r in enumerate(rows) if r["words"] == 2],
        "exact_missed": [i for i, p in enumerate(votes["exact"]) if p is None],
        "current_missed": [i for i, p in enumerate(votes["current"]) if p is None],
        "errors_or_absent": [i for i, p in enumerate(votes["exact"]) if not p or not p["hit"]],
    }
    return {
        "setup_ms": quantiles(setup_ms), "all_search_ms": quantiles([r["query_ms"] for r in rows]),
        "metrics": {name: {arm: summary([rows[i] for i in ids], [votes[arm][i] for i in ids], True)
                           for arm in ARMS} for name, ids in masks.items()},
        "pairs": {a + "_minus_" + b: paired(rows, votes, a, b) for a, b in (
            ("checked", "current"), ("checked", "exact"), ("checked", "text"),
            ("checked", "duration"), ("expand", "current"), ("rescue", "current"),
        )},
    }
