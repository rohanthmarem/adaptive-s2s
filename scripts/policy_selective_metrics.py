from collections import Counter
from dataclasses import dataclass
from math import ceil
from statistics import fmean


@dataclass(frozen=True)
class Example:
    reader: tuple[str, int]
    code: str
    status: str
    first: float | None
    agree: bool | None

    def __post_init__(self):
        if self.code not in set("ACWwQSRINF") or self.status not in {
            "answer", "failure", "abstention", "protected"
        }:
            raise ValueError("Invalid grade or proposal")
        if (self.code == "F") != (self.status == "failure"):
            raise ValueError("Inconsistent technical failure")
        if self.status == "protected":
            if self.first is not None or self.agree is not None or self.code != "I":
                raise ValueError("Unexpected protected record")
        elif type(self.first) not in {float, int} or not 0 <= self.first <= 1:
            raise ValueError("Missing or invalid confidence")
        if self.agree is not None and type(self.agree) is not bool:
            raise ValueError("Invalid agreement indicator")


def fidelity(data):
    counts = Counter()
    hits = Counter()
    for row, exact in data:
        if row.status not in {"answer", "abstention"} or type(exact) is not bool:
            raise ValueError("Expected a valid ASR calibration pair")
        counts[row.agree] += 1
        hits[row.agree] += exact
    if not counts:
        raise ValueError("No ASR fidelity training examples")
    pooled = (sum(hits.values()) + 1) / (sum(counts.values()) + 2)
    agree, disagree = [(hits[k] + 1) / (counts[k] + 2) for k in (True, False)]
    fallback = not counts[True] or not counts[False] or agree < disagree
    return {
        "agree": pooled if fallback else agree,
        "disagree": pooled if fallback else disagree,
        "missing": pooled,
        "pooled": fallback,
        "cells": {
            label: {"n": counts[k], "exact": hits[k]}
            for label, k in (("agree", True), ("disagree", False), ("missing", None))
        },
    }


def scores(row, rates):
    if row.status not in {"answer", "abstention"}:
        raise ValueError("Only valid responses are scored")
    rate = rates[{True: "agree", False: "disagree", None: "missing"}[row.agree]]
    return {"first": row.first, "asr": rate, "fusion": row.first * rate}


def cutoff(values, percent):
    if not values or type(percent) is not int or not 0 < percent <= 100:
        raise ValueError("Need positive labels and a valid retention target")
    return sorted(values, reverse=True)[ceil(percent * len(values) / 100) - 1]


def crossfit(data):
    readers = {r.reader for r, _ in data}
    if len(readers) < 2:
        raise ValueError("Not enough readers for cross-fitting")
    estimates = {
        reader: fidelity([(r, y) for r, y in data if r.reader != reader])
        for reader in readers
    }
    return [(r, scores(r, estimates[r.reader])) for r, _ in data]


def calibrate(data, percent, old):
    predicted = crossfit(data)
    positives = [s for r, s in predicted if r.code == "C"]
    if any(r.status != "answer" and r.code == "C" for r, _ in predicted):
        raise ValueError("Abstentions cannot be correct answers")
    thresholds = {
        name: cutoff([s[name] for s in positives], percent)
        for name in ("first", "asr", "fusion")
    }
    result = {}
    for name, threshold in thresholds.items():
        accepted = Counter(
            r.code for r, s in predicted if r.status == "answer" and s[name] >= threshold
        )
        result[name] = {"C": accepted["C"], "W": accepted["W"], "accepted": sum(accepted.values())}
    return {
        "n": len(data), "readers": len({r.reader for r, _ in data}),
        "grades": dict(Counter(r.code for r, _ in data)),
        "retention_percent": percent, "thresholds": thresholds | {"old": old},
        "fidelity": fidelity(data), "crossfit_counts": result,
        "fidelity_crossfit_brier": fmean(
            (s["asr"] - exact) ** 2 for (_, s), (_, exact) in zip(predicted, data, strict=True)
        ),
    }


def decide(row, name, rule):
    if row.status in {"failure", "abstention"}:
        return False
    if name == "baseline":
        return True
    if row.status == "protected":
        return False if name == "old" else None
    value = row.first if name == "old" else scores(row, rule["fidelity"])[name]
    return value >= rule["thresholds"][name]
