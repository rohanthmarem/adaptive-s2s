from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Observation:
    family: str
    reason: str
    structural: bool = False
    proposed: bool = False
    remaining: int | None = None
    answer_digest: str | None = None


def nearest_rank(ordered, level):
    return ordered[math.ceil(len(ordered) * level) - 1]


def family_uncertainty(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row.family].append(row.reason == "eligible")
    if len(groups) < 2:
        raise ValueError("Expected multiple wording families")
    counts = [(sum(group), len(group)) for _, group in sorted(groups.items())]
    hits = sum(a for a, _ in counts)
    omissions = [(hits - a) / (len(rows) - b) for a, b in counts]
    rng = random.Random(110471)
    draws = []
    for _ in range(10000):
        yes = total = 0
        for _ in counts:
            a, b = rng.choice(counts)
            yes += a
            total += b
        draws.append(yes / total)
    draws.sort()
    return {
        "families": len(counts),
        "leave_one_out": [min(omissions), max(omissions)],
        "interval": [nearest_rank(draws, p) for p in (0.025, 0.975)],
    }


def summarize(rows):
    if len(rows) != 460:
        raise ValueError("Expected the complete validation denominator")
    reasons = Counter(row.reason for row in rows)
    hits = reasons["eligible"]
    if any(not row.structural or not row.proposed or row.remaining is None or row.remaining < 0
           for row in rows if row.reason == "eligible"):
        raise ValueError("Inconsistent confirmed proposal")
    remaining = sorted(row.remaining for row in rows if row.reason == "eligible")
    uncertainty = family_uncertainty(rows)
    unique = Counter(row.answer_digest for row in rows if row.answer_digest is not None)
    decision = "impossible" if hits <= 230 else (
        "eligible_for_review" if uncertainty["interval"][0] > 0.5 else "inconclusive"
    )
    return {
        "turns": len(rows),
        "hits": hits,
        "rate": hits / len(rows),
        "reasons": dict(sorted(reasons.items())),
        "structural_upper_count": sum(row.structural for row in rows),
        "proposals": sum(row.proposed for row in rows),
        "discarded": dict(sorted(Counter(
            row.reason for row in rows if row.proposed and row.reason != "eligible"
        ).items())),
        "content_tokens_remaining_histogram": dict(sorted(Counter(remaining).items())),
        "distinct_valid_replies": len(unique),
        "repeated_valid_turns_after_first": sum(unique.values()) - len(unique),
        "cluster": uncertainty,
        "decision": decision,
        "timed_claim": False,
        "promotion": False,
    }
