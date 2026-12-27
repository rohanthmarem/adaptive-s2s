from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

from reasoning_contrast_offer import (
    checked,
    digest,
    record,
    records,
    stamp,
    token,
    write,
)
from reasoning_contrast_offer_ratings import concordance, panels

PRIMARY = ("raw", "spoken")
DISPLAY = ("text", "oracle", "midpoint", "adaptive", "always", "swapped")
RATES = (0, 0.25, 0.5, 0.75, 1)
ADMISSION = ("defer", "recap")


class Case(NamedTuple):
    group: str
    pair: str
    source: str
    service: str
    wording: str
    stimulus: tuple
    listeners: int
    doubt: bool
    role: str | None
    decisions: dict
    judgment: float
    cue: float
    body_id: str


def grouped(rows, key):
    buckets = defaultdict(list)
    for item in rows:
        buckets[key(item)].append(item)
    return buckets


def action_ok(row, name):
    return row.decisions[name] == (row.role if row.doubt else "recap")


def asks(row, name):
    return row.decisions[name] not in ADMISSION


def exact_text(body, action, text):
    if action == "defer":
        return not text
    fields = dict(body["fields"])
    names = fields if action == "recap" else [action]
    if text.endswith("?") != (action != "recap"):
        return False
    for name in names:
        if fields[name] not in text or fields[name] not in body["current"]:
            return False
    return sorted(re.findall(r"\d+", text)) == sorted(
        word for key in names for word in re.findall(r"\d+", fields[key])
    )


def read():
    lock = json.loads(record("lock").read_text())
    for key, expected in lock["scripts"].items():
        checked(Path("scripts") / f"reasoning_contrast_offer_{key}.py", expected)
    inputs = json.loads(checked(record("inputs"), lock["inputs"]).read_text())["hashes"]
    outcomes = json.loads(
        checked(record("outcomes"), lock["outcomes_manifest"]).read_text()
    )["hashes"]
    paths = (
        records("hold.jsonl", inputs),
        records("hold.intervene.jsonl", inputs),
        records("hold.jsonl", outcomes, "outcomes"),
        records("predictions.jsonl", {"predictions.jsonl": lock["predictions"]}, ""),
    )
    data = defaultdict(list)
    seen = set()
    arms = None
    errors = 0
    for observation, view, outcome, result in zip(*paths, strict=True):
        identity = observation["id"]
        if (
            identity in seen
            or not identity == view["id"] == outcome["id"] == result["id"]
        ):
            raise ValueError("Broken join")
        seen.add(identity)
        body = observation["body"]
        predicted = result["responses"]
        if arms is None:
            arms = sorted(predicted)
        if sorted(predicted) != arms or not set(predicted.values()) <= set(
            ADMISSION
        ) | set(dict(body["fields"])):
            raise ValueError("Invalid action")
        if (not body["reliable"] or not body["read_only"]) and set(
            predicted.values()
        ) != {"defer"}:
            raise ValueError("Unreliable or side-effecting turn was accepted")
        errors += int(not exact_text(body, predicted["adaptive"], result["text"]))
        role = outcome["role"]
        doubt = outcome["condition"] == "doubt"
        expected = "defer" if not role else (role if doubt else "recap")
        if expected != outcome["response"] or view["state"] != int(doubt):
            raise ValueError("Invalid outcome or intervention")
        data[outcome["panel"]].append(
            Case(
                outcome["group"],
                outcome["pair"],
                outcome["source"],
                outcome["service"],
                token(body["reaction"]),
                tuple(outcome["stimulus"]),
                outcome["cue_group"],
                doubt,
                role,
                predicted,
                outcome["audit_perception"],
                observation["cue"]["three"],
                token(body),
            )
        )
    if len(seen) != lock["rows"]:
        raise ValueError("Missing trials")
    for cases in data.values():
        for pair in grouped(cases, lambda r: r.pair).values():
            if (
                len(pair) != 2
                or pair[0].body_id != pair[1].body_id
                or pair[0].doubt == pair[1].doubt
            ):
                raise ValueError("Broken text match")
    return data, arms, errors


def quartets(rows):
    groups = grouped(rows, lambda r: r.group)
    for block in groups.values():
        if (
            len(block) != 4
            or len({(r.role, r.doubt) for r in block}) != 4
            or len({r.role for r in block}) != 2
        ):
            raise ValueError("Unbalanced history crossing")
        if len({(r.stimulus, r.listeners, r.wording) for r in block}) != 1:
            raise ValueError("Unmatched contexts")
        if len({(r.doubt, r.cue, r.judgment) for r in block}) != 2:
            raise ValueError("Cue changed with context")
    return list(groups.values())


def metric(blocks, name):
    rows = [row for group in blocks for row in group]
    n = len(rows)
    right = sum(r.doubt and action_ok(r, name) for r in rows)
    needless = sum(not r.doubt and asks(r, name) for r in rows)
    wrong = sum(r.doubt and asks(r, name) and not action_ok(r, name) for r in rows)
    return {
        "strict": sum(action_ok(r, name) for r in rows),
        "all_four": sum(all(action_ok(r, name) for r in block) for block in blocks),
        "both_doubts": sum(
            all(action_ok(r, name) for r in block if r.doubt) for block in blocks
        ),
        "resolved": n // 2 + right,
        "doubt_clarified": right,
        "wrong_term": wrong,
        "unnecessary": needless,
        "questions": right + needless + wrong,
        "defer": sum(r.decisions[name] == "defer" for r in rows),
    }


def matched(stats, n):
    eligible = stats["always"]["questions"]
    q = stats["adaptive"]["questions"]
    if q > eligible:
        raise ValueError("Ask rate exceeds scope")
    rate = q / max(1, eligible)
    guaranteed = stats["always"]["both_doubts"]
    both = (
        math.comb(q, 2) * math.comb(eligible - q, 2) / (6 * math.comb(eligible, 4))
        if eligible >= 4
        else 0
    )
    benefit = stats["always"]["doubt_clarified"] * rate
    return {
        "eligible": eligible,
        "expected_questions": q,
        "rate": round(rate, 5),
        "strict": round(benefit + eligible / 2 * (1 - rate), 3),
        "unnecessary": q / 2,
        "resolved": round(n / 2 + benefit, 3),
        "all_four": round(guaranteed * both, 3),
    }


def sensitivity(stats, n):
    result = {}
    for name in ("oracle", "adaptive", "always"):
        observed = stats[name]
        hit = observed["doubt_clarified"]
        miss = observed["wrong_term"]
        result[name] = {
            "targeted": [(n / 2 + p * hit + (1 - p) * miss) / n for p in RATES],
            "open_same_turns": [(n / 2 + p * (hit + miss)) / n for p in RATES],
        }
    result["open_every_turn"] = [(1 + p) / 2 for p in RATES]
    return {
        k: {scenario: [round(x, 5) for x in v] for scenario, v in table.items()}
        if isinstance(table, dict)
        else table
        for k, table in result.items()
    }


def vector(block):
    def resolved(name):
        return sum(r.doubt and action_ok(r, name) for r in block) / 4

    def complete(name):
        return float(all(action_ok(r, name) for r in block))

    return {
        "adaptive_all_four": complete("adaptive"),
        "adaptive_minus_text_resolved": resolved("adaptive"),
        "adaptive_minus_midpoint_resolved": resolved("adaptive") - resolved("midpoint"),
        "adaptive_minus_swapped_resolved": resolved("adaptive") - resolved("swapped"),
        "adaptive_minus_additive_resolved": resolved("adaptive") - resolved("additive"),
        "adaptive_unnecessary_on_confident": sum(
            not r.doubt and asks(r, "adaptive") for r in block
        )
        / 2,
        "oracle_minus_recency_all_four": complete("oracle")
        - complete("oracle_no_prior"),
    }


def intervals(blocks, draws=2000):
    rng = random.Random(90113)
    vectors = [vector(block) for block in blocks]
    keys = list(vectors[0])
    s_values = sorted({b[0].stimulus for b in blocks})
    l_values = sorted({b[0].listeners for b in blocks})
    ids = [
        (s_values.index(block[0].stimulus), l_values.index(block[0].listeners))
        for block in blocks
    ]
    vectors = [list(item.values()) for item in vectors]
    estimates = [[] for _ in keys]
    for _ in range(draws):
        s = Counter(rng.choices(range(len(s_values)), k=len(s_values)))
        l = Counter(rng.choices(range(len(l_values)), k=len(l_values)))
        total = 0
        accum = [0.0] * len(keys)
        for i in rng.choices(range(len(blocks)), k=len(blocks)):
            u, v = ids[i]
            weight = s[u] * l[v]
            if weight:
                total += weight
                for j, val in enumerate(vectors[i]):
                    accum[j] += weight * val
        if total:
            for bucket, value in zip(estimates, accum, strict=True):
                bucket.append(value / total)
    result = {}
    for key, values in zip(keys, estimates, strict=True):
        values.sort()
        result[key] = [
            round(values[int(q * (len(values) - 1))], 5) for q in (0.025, 0.975)
        ]
    return {
        "draws": len(estimates[0]),
        "stimuli": len(s_values),
        "triplets": len(l_values),
        "percentile_95": result,
    }


def panel(rows, arms):
    blocks = quartets(rows)
    stats = {name: metric(blocks, name) for name in arms}
    strata = {}
    for attr in ("source", "service"):
        for key, subset in grouped(
            blocks, lambda b, attr=attr: getattr(b[0], attr)
        ).items():
            strata[key] = {
                "quartets": len(subset),
                "arms": {name: metric(subset, name) for name in DISPLAY},
            }
    return {
        "turns": len(rows),
        "quartets": len(blocks),
        "arms": stats,
        "rate_matched_expectation": matched(stats, len(rows)),
        "resolution_sensitivity": sensitivity(stats, len(rows)),
        "conditional_intervals": intervals(blocks),
        "strata": strata,
    }


def guard_summary(rows, arms):
    pairs = grouped(rows, lambda r: r.pair).values()
    return {
        "pairs": len(pairs),
        "arms": {
            name: {
                "switches": sum(
                    a.decisions[name] != b.decisions[name] for a, b in pairs
                ),
                "questions": sum(asks(r, name) for r in rows),
                "non_defer": sum(r.decisions[name] != "defer" for r in rows),
            }
            for name in arms
        },
    }


def cue_agreement(rows):
    unique = grouped(rows, lambda r: (r.stimulus, r.listeners))
    order = Counter()
    for candidates in unique.values():
        mapping = {(r.doubt, r.cue, r.judgment) for r in candidates}
        if len(mapping) != 2:
            raise ValueError("Inconsistent repeated cue")
        (_, a, x), (_, b, y) = sorted(mapping)
        order["ordered" if a > b else "tied" if a == b else "reversed"] += 1
        order["auditor_ordered"] += int(x > y)
        order["same_direction_as_auditor"] += int((a - b) * (x - y) > 0)
    return {"distinct_triplet_stimuli": len(unique), **order}


def score():
    data, arms, errors = read()
    controls = {k: v for k, v in data.items() if k not in PRIMARY}
    observed = [
        case for k, rows in controls.items() if k != "undetected_asr" for case in rows
    ]
    relevant = (
        "adaptive",
        "oracle",
        "oracle_open_scope",
        "midpoint",
        "ungated_diagnostic",
    )
    report = {
        "lock": digest(record("lock")),
        "literal_errors": errors,
        "perception": concordance(panels()),
        "held_perception": cue_agreement(data["raw"]),
        "panels": {name: panel(data[name], arms) for name in PRIMARY},
        "visible_controls": guard_summary(observed, relevant),
        "controls": {k: guard_summary(v, relevant) for k, v in controls.items()},
    }
    target = record("results")
    date = json.loads(target.read_text())["created"] if target.exists() else stamp()
    write(target, report | {"created": date})
    print(
        json.dumps(
            {
                "exact_copy_errors": errors,
                "visible": report["visible_controls"],
                "raw": report["panels"]["raw"]["arms"]["adaptive"],
            }
        )
    )
