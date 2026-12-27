from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

from inkling_duplex.phrases import speakable
from scripts.utterance_boundary.development import cases
from scripts.utterance_boundary.replay import Case, Schedule, deadline

TRACES = {
    "q2": ("out/decode/q2-residency/controls-optimized/rows.jsonl",
           "881df8ffeee46b5836f0f77d1aed41da7c0d2f87085f58b7c7397b142f6cb236"),
    "q4": ("out/decode/pieces.jsonl", "00e1026439a485430736e98412aeb13d8a4c6cdc41e1414705833079b68945a5"),
}
MELD = "datasets--ajyy--MELD_audio/snapshots/90175e5207b0f1fb6f3742b3d9036b0fda509086/train.csv"
MELD_HASH = "4e3907e95e7ad4fd413a5a58d807dee79ebdb0c16b050cd33c3a3ac35ddb9ebf"
SEED = "20261227-110949"
STRATA = {
    "random": (40, r"."),
    "initials": (40, r"(?<!\w)(?:[A-Za-z]\.){2,}|(?<!\w)[A-Z]\.\s+[A-Z]"),
    "titles": (40, r"\b(?:M[a-z]{1,3}|Dr|Prof|Rev|St|Capt|Lt|Gen)\.\s+[\w]"),
    "figures": (40, r"[$£€¥]|\d[.,:/-]\d|\b[A-Z][a-z]+\.?\s+\d"),
    "quotes": (40, r"""["“«(\x93].*?\s.*?["”»)\x94]"""),
    "short_dot": (40, r"\b[A-Za-z]{1,4}\.\s+[A-Z]"),
    "terminal": (40, r"\S+\s+\S+[.!?]\s+\S"),
}


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def traces():
    results = []
    for name, (source, expected) in TRACES.items():
        if digest(source) != expected:
            raise ValueError("Previously measured token stream changed")
        for i, line in enumerate(Path(source).read_text().splitlines()):
            row = json.loads(line)
            text = row["text"]
            if "<" in text or not text or row["token_times"][0] != row["first_token_s"]:
                raise ValueError("Recheck stripping and token timestamps")
            at = tuple(float(t) * 1000 for t in row["token_times"])
            schedule = Schedule(tuple(row["pieces"]), at, row["total_s"] * 1000)
            schedule.check(text)
            family = name + "_" + row.get("suite", "scheduling")
            results.append((Case(f"{name}.{i}", family, text), schedule))
    if Counter(r.family for r, _ in results) != {"q2_control": 110, "q2_scheduling": 24, "q4_scheduling": 6}:
        raise ValueError("Unexpected trace coverage")
    return results


def canonical(text):
    return speakable(text).casefold()


def held():
    source = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub")) / MELD
    if digest(source) != MELD_HASH:
        raise ValueError("Unrecognized MELD training transcript")
    seen = {canonical(r.text) for r in cases()} | {canonical(r.text) for r, _ in traces()}
    registry = set()
    pool = []
    counts = Counter()
    with source.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            counts["input"] += 1
            text = r["Utterance"]
            cleaned = canonical(text)
            if len(cleaned.split()) < 2:
                counts["under_two_words"] += 1
            elif cleaned in seen:
                counts["development_or_trace_overlap"] += 1
            elif cleaned in registry:
                counts["duplicate"] += 1
            else:
                registry.add(cleaned)
                pool.append((fingerprint([SEED, cleaned]), text, r["Dialogue_ID"]))
    pool.sort()
    selected, assigned = [], set()
    for family, (limit, expression) in STRATA.items():
        n = 0
        for key, text, group in pool:
            if key in assigned or not re.search(expression, text):
                continue
            selected.append((Case(f"{family}.{n:02}", family, text), key, group))
            assigned.add(key)
            n += 1
            if n == limit:
                break
    counts["eligible"] = len(pool)
    counts["unselected"] = len(pool) - len(selected)
    return [v[0] for v in selected], {
        "flow": dict(counts), "strata": dict(Counter(r.family for r, _, _ in selected)),
        "dialogues": len({g for _, _, g in selected}), "order": fingerprint([(r.key, k) for r, k, _ in selected]),
    }


def terms(case):
    return [m for m in re.finditer(r"\S+", case.text) if speakable(m[0])]


def trace_keys():
    result = {}
    for case, _ in traces():
        text = speakable(case.text)
        if text not in result:
            result[text] = replace(case, key=f"trace.{len(result):03}", family="trace")
    return result


def label(case, spec):
    words = terms(case)
    spans, targets = [], []
    for field in spec.split():
        if field == "-":
            continue
        if field.startswith(("!", "~")):
            index = int(field[1:])
            if not 1 < index < len(words):
                raise ValueError("Invalid terminal landmark")
            end = words[index - 1].end()
            targets.append((len(speakable(case.text[:end])), deadline(case.text, end, field[0] == "~")))
        else:
            indexes = list(map(int, field.split("-")))
            if len(indexes) not in {1, 2} or not 1 <= indexes[0] <= indexes[-1] <= len(words):
                raise ValueError("Invalid protected words")
            a, b = words[indexes[0] - 1].start(), words[indexes[-1] - 1].end()
            spans.append((len(speakable(case.text[:a])), len(speakable(case.text[:b]))))
    result = Case(case.key, case.family, case.text, tuple(spans), tuple(targets))
    if len(targets) > 1 or any(result.protected(end) for end, _ in targets):
        raise ValueError("Inconsistent terminal and protection annotations")
    return result


def labeled():
    from scripts.utterance_boundary.constraints import ORDER, RULES, TRACE

    rows, info = held()
    keys = {f"{family}.{i:02}": spec for family, items in RULES.items() for i, spec in enumerate(items)}
    if set(keys) != {r.key for r in rows} or info["order"] != ORDER:
        raise ValueError("Incomplete or misaligned dialogue annotations")
    trace_cases = trace_keys()
    trace_spec = dict(zip(trace_cases, TRACE, strict=True))
    timed = [(label(r, trace_spec[speakable(r.text)]), schedule) for r, schedule in traces()]
    return [label(r, keys[r.key]) for r in rows], info, timed
