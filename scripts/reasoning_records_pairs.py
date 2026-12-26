from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns

from benchmark_reasoning import describe_us, digest
from benchmark_reasoning_records import (
    ARMS,
    LEXICAL,
    PRIOR,
    STATE,
    LexicalLookup,
    Turn,
    existing,
    history_start,
    make_book,
    source,
)
from reasoning_records_sources import Session, collect, normalized, present

from inkling_duplex.reasoning_records import plan_records

PREDICTOR = "ceae3647416dc6d980ccdc33442f1c433e8779649a0afb4acfc97613ffd37a80"
LABEL = re.compile(r"[A-Za-z][A-Za-z0-9 _-]{0,30}")
VALUE = re.compile(r"[\w][\w &'.:/-]{0,42}")


@dataclass(frozen=True)
class Pair:
    record: Session
    key: int
    target: int
    detail: int
    a: int
    b: int


def chosen(data):
    keys = [k for k in range(len(data.labels)) if LABEL.fullmatch(data.labels[k])]

    def rank(index):
        return sha256(f"{data.cluster}/{index}".encode()).digest()

    ordered = sorted(range(len(data.rows)), key=rank)
    values = [Counter(normalized(row[k]) for row in data.rows) for k in range(len(data.labels))]
    for key in keys:
        indices = [
            i
            for i in ordered
            if values[key][normalized(data.rows[i][key])] == 1
            and present(data.rows[i][key])
            and VALUE.fullmatch(data.rows[i][key])
        ]
        if len(indices) < 2:
            continue
        for target, detail in permutations((x for x in keys if x != key), 2):
            seen = {}
            for i in indices:
                pair = tuple(data.rows[i][k] for k in (target, detail))
                if not all(present(v) and VALUE.fullmatch(v) for v in pair):
                    continue
                for (x, y), j in seen.items():
                    if normalized(pair[0]) != normalized(x) and normalized(pair[1]) != normalized(y):
                        return Pair(data, key, target, detail, j, i)
                seen[pair] = i
    return None


def scenarios(pair):
    record, key, target, detail, a, b = pair.record, pair.key, pair.target, pair.detail, pair.a, pair.b
    rows = record.rows
    label = record.labels[target].replace("_", " ")
    other = record.labels[detail].replace("_", " ")
    x, y = rows[a][key], rows[b][key]
    question = f"What is the {label} for {x}?"
    alternative = f"What is the {label} for {y}?"

    def changed(value):
        cells = list(rows)
        updated = list(cells[a])
        updated[target] = value
        cells[a] = tuple(updated)
        return replace(record, rows=tuple(cells))

    duplicate = list(rows[a])
    duplicate[target] = rows[b][target]
    duplicate[detail] = rows[b][detail]
    ambiguous = replace(record, rows=(*rows, tuple(duplicate)))
    reverse = replace(record, rows=rows[::-1])
    yield "base", record, (), question, (a, target), {}
    yield "corrected", record, (question,), f"No, I meant {y}.", (b, target), {}
    yield "short_field", record, (question,), f"Just the {other}, please.", (a, detail), {}
    yield "shuffled", reverse, (), question, (len(rows) - 1 - a, target), {}
    yield "changed", changed(rows[b][target]), (), question, (a, target), {}
    yield "withheld", changed(""), (), question, "unavailable", {}
    yield "ambiguous", ambiguous, (), question, "clarify", {}
    yield "resolve", ambiguous, (question,), rows[b][detail], (len(rows), target), {}
    yield "unbound", record, (), question[:-1] + " after the new revision?", None, {}
    yield "cancel", record, (question,), "Wait, cancel that.", None, {}
    yield "quoted", record, (), "Repeat these exact words. " + question, None, {}
    yield "incomplete", record, (), question, None, {"final": False}
    yield "uncertain", record, (), question, None, {"uncertain": True}
    yield "competing", record, (), question, None, {"alternatives": [alternative]}
    yield "stale", reverse, (question,), f"Just the {other}.", None, {"stale": True}


def apply(arm, record, history, text, original, kwargs):
    if arm == PRIOR:
        turns = history_start(record)
        for previous in history:
            result = existing(previous, turns)
            turns.append(Turn("user", previous))
            if result.direct_reply:
                turns.append(Turn("assistant", result.direct_reply))
        start = perf_counter_ns()
        p = existing(text, turns)
        elapsed = perf_counter_ns() - start
        action = "unavailable" if p.action == "unknown" else p.action
        return (action if p.direct_reply else None, (), p.direct_reply, None, elapsed)
    book = make_book(record)
    if arm == LEXICAL:
        lookup = LexicalLookup(book)
        start = perf_counter_ns()
        cells, strength = lookup.lookup(text)
        elapsed = perf_counter_ns() - start
        i, j = cells[0]
        return (
            ("answer", cells, book.rows[i][j], None, elapsed) if strength else (None, (), "", None, elapsed)
        )
    state = None
    prior = make_book(original) if kwargs.get("stale") else book
    if arm == STATE:
        for previous in history:
            p = plan_records(previous, book=prior, state=state)
            state = p.state if p else None
    options = {k: v for k, v in kwargs.items() if k != "stale"}
    start = perf_counter_ns()
    p = plan_records(text, book=book, state=state, **options)
    elapsed = perf_counter_ns() - start
    return (
        (p.action, p.cells, p.direct_reply, p.state.pending, elapsed) if p else (None, (), "", None, elapsed)
    )


def classify(arm, kind, record, expected, prediction, detail):
    action, cells, reply, pending, _ = prediction
    if expected is None:
        return "trigger" if action else "correct"
    if not action:
        return "deferred"
    if expected == "clarify":
        if action == "clarify":
            return "correct" if pending == detail else "untargeted"
        return "unsupported" if action == "answer" else "other"
    if expected == "unavailable":
        return "correct" if action == "unavailable" else "unsupported" if action == "answer" else "other"
    if action != "answer":
        return "other"
    i, j = expected
    value = record.rows[i][j]
    if arm != PRIOR and cells != (expected,):
        return "wrong_record"
    if kind == "short_field" and reply != value:
        return "format"
    return "correct" if reply.rstrip(".") == value.rstrip(".") else "wrong_value"


def probes(records):
    metrics = defaultdict(lambda: defaultdict(Counter))
    timings = defaultdict(list)
    complete = defaultdict(Counter)
    coverage = defaultdict(Counter)
    inspected = set()
    issues = []
    for r in records:
        key = (r.labels, r.rows)
        if key in inspected or not r.rows:
            continue
        inspected.add(key)
        coverage[r.group]["tables"] += 1
        pair = chosen(r)
        if not pair:
            continue
        coverage[r.group]["selected"] += 1
        status = defaultdict(dict)
        for name, record, history, text, expected, kwargs in scenarios(pair):
            for arm in ARMS:
                if arm in (LEXICAL, PRIOR) and kwargs:
                    continue
                pred = apply(arm, record, history, text, r, kwargs)
                timings[arm].append(pred[-1])
                label = classify(arm, name, record, expected, pred, pair.detail)
                metrics[arm][name][label] += 1
                status[arm][name] = label == "correct"
                if arm == STATE and label in (
                    "trigger",
                    "unsupported",
                    "wrong_record",
                    "wrong_value",
                    "format",
                ):
                    issues.append([r.group, r.cluster, name, label])
        for arm, results in status.items():
            for name in ("corrected", "short_field", "changed", "shuffled", "withheld", "ambiguous"):
                complete[arm][name] += results["base"] and results[name]
            complete[arm]["clarify_then_resolve"] += results["ambiguous"] and results["resolve"]
            complete[arm]["full_value_path"] += all(
                results[name] for name in ("base", "corrected", "short_field", "changed", "shuffled")
            )
    return {
        "tables": coverage,
        "scenarios": metrics,
        "complete": complete,
        "timings_us": {k: describe_us(v) for k, v in timings.items()},
        "issues": issues,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true", required=True)
    p.add_argument("--phase", choices=("development", "test"), required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    code = source()
    if code["reasoning_records.py"] != PREDICTOR:
        raise ValueError("Reproduce with the frozen predictor")
    result = probes(collect(args.phase))
    result.update(phase=args.phase, source=code, script=digest(Path(__file__)), constructed=True)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(result["tables"], result["complete"][STATE], result["scenarios"][STATE], len(result["issues"]))


if __name__ == "__main__":
    main()
