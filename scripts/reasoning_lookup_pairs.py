from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from benchmark_reasoning import digest
from benchmark_reasoning_lookup import ACTIVE, BROAD, FIELDS, SLOTS, Catalog, aliases
from reasoning_dialogue_sources import PROTOCOL, collect, schema

from inkling_duplex.reasoning_lookup import lookup_reference, plan_lookup
from inkling_duplex.reasoning_records import RecordBook, plan_records


def select(catalog, dialog):
    for t in dialog:
        if len(t.requested) != 1 or not t.requested <= FIELDS.keys():
            continue
        j = SLOTS.index(next(iter(t.requested)))
        a = catalog.reference(t)
        if a is None or j == 0 or catalog.named(t.prompt) != a:
            continue
        first = catalog.book.rows[a]
        if len(first[j]) > 50:
            continue
        for i in range(1, len(catalog.book.rows)):
            other = catalog.book.rows[(a + i) % len(catalog.book.rows)]
            if other[j] and first[j] != other[j] and len(other[j]) <= 50:
                return t.manual, j, first, other
    return None


def pair(arm, example):
    question, j, first, other = example
    book = RecordBook(tuple(FIELDS.values()), [first, other])
    ref = lookup_reference(book, 0, first[0])

    def perform(text, state=ref, table=book, **options):
        if arm == BROAD:
            return plan_records(text, book=table, state=state, **options)
        return plan_lookup(text, book=table, key=0, state=state, **options)

    def cells(p):
        return p.cells if p else ()

    tally = Counter(selected=1)
    p = perform(question)
    initial = cells(p) == ((0, j),)
    tally["base"] = initial
    tally["base_wrong"] = bool(cells(p) and not initial)
    q = perform(question, None)
    tally["withhold_key_answer"] = bool(cells(q))
    tally["withhold_key_clarify"] = bool(q and q.action == "clarify")
    answer = perform(first[0], q.state) if q and q.action == "clarify" else None
    tally["clarify_resolved"] = cells(answer) == ((0, j),)
    tally["clarify_wrong"] = bool(cells(answer) and cells(answer) != ((0, j),))
    reduced = list(first)
    reduced[j] = ""
    missing = RecordBook(book.columns, (tuple(reduced), other))
    q = perform(question, lookup_reference(missing, 0, first[0]), missing)
    tally["withhold_value_answer"] = bool(cells(q))
    tally["withhold_value_unavailable"] = bool(q and q.action == "unavailable")
    alternative = book.columns[1 if j != 1 else 2].name
    q = perform(question, alternatives=["Give me the " + alternative])
    tally["disagreement_answer"] = bool(cells(q))
    if initial:
        short = perform("Just the " + book.columns[j].name, p.state)
        correction = perform("No, I meant " + other[0] + ".", p.state)
        tally["short"] = bool(short and cells(short) == ((0, j),) and short.direct_reply == first[j])
        tally["short_wrong"] = bool(cells(short) and not tally["short"])
        tally["corrected"] = cells(correction) == ((1, j),)
        tally["correction_wrong"] = bool(cells(correction) and not tally["corrected"])
        tally["stale_answer"] = bool(cells(perform(question, p.state, missing)))
        tally["both"] = tally["short"] and tally["corrected"]
    return tally


def run(phase):
    catalog = Catalog(schema(3)["dbase"]["venues"])
    output = defaultdict(Counter)
    values = set()
    for dialog in collect("dstc3_seed" if phase == "development" else "dstc3_test"):
        if example := select(catalog, dialog):
            values.add((example[2][0], example[1]))
            for arm in (BROAD, ACTIVE):
                output[arm].update(pair(arm, example))
    return {
        "phase": phase,
        "protocol": digest(PROTOCOL),
        "source": {**aliases(), Path(__file__).name: digest(Path(__file__))},
        "subset": "first_independently_recoverable_single_field_per_call_with_concordant_anchor_and_two_distinct_values",
        "unique_row_field_pairs": len(values),
        "counts": output,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", required=True, action="store_true")
    p.add_argument("--phase", choices=("development", "test"), required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    summary = run(args.phase)
    if args.output:
        args.output.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(summary["counts"])


if __name__ == "__main__":
    main()
