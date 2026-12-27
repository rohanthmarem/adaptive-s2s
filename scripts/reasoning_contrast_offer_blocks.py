from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal

from reasoning_contrast_offer import token
from reasoning_contrast_offer_source import shape
from spoken_reasoning_numbers import integer_words

SERVICES = {
    "train": {"Movies_1", "Weather_1"},
    "development": {"Hotels_2"},
    "hold": {"Buses_1", "Buses_2", "Flights_1", "Flights_2", "Calendar_1"},
}


def identifier(row):
    return token("offer", row["dialogue"], row["index"])


def signature(row):
    return (
        row["service"],
        tuple(t["key"] for t in row["terms"]),
        tuple(sorted(row["extras"].items())),
        tuple(tuple(c) for c in row["count"]),
    )


def canonical(row):
    return tuple(shape(t["canonical"]) for t in row["terms"])


def mask(row):
    return shape(replace(row, lambda *_: " field "))


def replace(row, transform):
    text = row["text"]
    order = sorted(enumerate(row["terms"]), key=lambda pair: -pair[1]["start"])
    for position, term in order:
        start, stop = term["start"], term["stop"]
        if text[start:stop] != term["value"]:
            raise ValueError("Not a literal span")
        text = text[:start] + transform(position, term) + text[stop:]
    return text


def read_aloud(term):
    value = term["value"]
    reference = term["canonical"]
    money = re.fullmatch(r"\$\s*([0-9]{1,5})(?:\.00)?", value)
    if money and re.fullmatch(r"\d+(?:\.0+)?", reference):
        n = int(money[1])
        if Decimal(reference) == n:
            return integer_words(n) + (" dollar" if n == 1 else " dollars")
    time = re.fullmatch(
        r"(\d{1,2})(?::(\d{2}))?\s*([ap])\.?\s*m\.?", value, re.IGNORECASE
    )
    if time:
        hour = int(time[1])
        minute = int(time[2] or "0")
        period = time[3].lower()
        clock = hour % 12 + 12 * int(period == "p")
        if (
            1 <= hour <= 12
            and 0 <= minute < 60
            and reference == f"{clock:02d}:{minute:02d}"
        ):
            spoken = integer_words(hour)
            if minute:
                spoken += (" oh " if minute < 10 else " ") + integer_words(minute)
            return spoken + " " + period + " m"
    return value


def coherent(row, pair):
    names = [t["key"] for t in row["terms"]]
    if names == ["available_end_time", "available_start_time"]:
        end, start = (t["canonical"] for t in pair)
        return all(re.fullmatch(r"\d\d:\d\d", t) for t in [start, end]) and start < end
    return True


def prior(current, donor, changed, natural):
    terms = [
        t if natural or pos == changed else current["terms"][pos]
        for pos, t in enumerate(donor["terms"])
    ]
    if not coherent(current, terms):
        return None
    for position, term in enumerate(terms):
        if (shape(term["canonical"]) != canonical(current)[position]) != (
            position == changed
        ):
            raise ValueError("Incorrect single-field intervention")
    raw = replace(donor, lambda i, _: terms[i]["value"])
    if natural and raw != donor["text"]:
        raise ValueError("Unedited donor mismatch")
    return {
        "raw": raw,
        "spoken": replace(donor, lambda i, _: read_aloud(terms[i])),
        "old": terms[changed]["value"],
    }


def build(current, a, b, natural):
    if not coherent(current, current["terms"]):
        return None
    if len({current["dialogue"], a["dialogue"], b["dialogue"]}) != (
        3 if natural else 2
    ):
        return None
    if not signature(current) == signature(a) == signature(b):
        raise ValueError("Incompatible proposals")
    if mask(current) in (mask(a), mask(b)):
        return None
    priors = [prior(current, case, i, natural) for i, case in enumerate((a, b))]
    if not all(priors) or len({p["raw"] for p in priors}) != 2:
        return None
    return {
        "id": token("cross", identifier(current), identifier(a), identifier(b)),
        "current": current,
        "kind": "untouched" if natural else "edited",
        "history": priors,
        "both": None if natural else a["text"],
        "sources": sorted({r["dialogue"] for r in [current, a, b]}),
        "templates": sorted({mask(current), mask(a), mask(b)}),
    }


def grouping(cards):
    buckets = defaultdict(list)
    for row in cards:
        if row["act"] == "OFFER":
            buckets[signature(row)].append(row)
    used, earlier = set(), set()
    groups = {}
    for split in ("hold", "development", "train"):
        accepted = []
        templates = set()
        for key, pool in sorted(buckets.items()):
            if key[0] not in SERVICES[split]:
                continue
            rows = sorted([r for r in pool if mask(r) not in earlier], key=identifier)
            ids = {id(r): canonical(r) for r in rows}
            for natural in (True, False):
                for current in rows:
                    if current["dialogue"] in used:
                        continue
                    first, second = ids[id(current)]
                    others = [
                        r
                        for r in rows
                        if r["dialogue"] not in used
                        and r["dialogue"] != current["dialogue"]
                    ]
                    if natural:
                        left = [
                            r
                            for r in others
                            if ids[id(r)][0] != first and ids[id(r)][1] == second
                        ]
                        right = [
                            r
                            for r in others
                            if ids[id(r)][0] == first and ids[id(r)][1] != second
                        ]
                        pairs = ((a, b) for a in left for b in right)
                    else:
                        pairs = (
                            (r, r)
                            for r in others
                            if ids[id(r)][0] != first and ids[id(r)][1] != second
                        )
                    for a, b in pairs:
                        item = build(current, a, b, natural)
                        if item:
                            accepted.append(item)
                            used.update(item["sources"])
                            templates.update(item["templates"])
                            break
        earlier.update(templates)
        groups[split] = sorted(accepted, key=lambda row: row["id"])
    return groups
