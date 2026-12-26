from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter_ns

from benchmark_reasoning import ROOT, describe_us, digest
from benchmark_reasoning_records import Turn, existing, source
from reasoning_dialogue_sources import (
    MODES,
    PROTOCOL,
    collect,
    interval,
    normalized,
    schema,
)

from inkling_duplex.reasoning_lookup import YesNoColumn, lookup_reference, plan_lookup
from inkling_duplex.reasoning_records import Column, RecordBook, plan_records

FIELDS = {
    "name": Column("name", ("venue name",)),
    "addr": Column("address", ("street address",)),
    "phone": Column("phone number", ("telephone number", "phone", "contact number")),
    "postcode": Column("post code", ("postcode", "postal code")),
    "pricerange": Column("price range", ("price bracket",)),
    "price": Column("price", ("cost",)),
    "area": Column("area", ("neighborhood", "part of town")),
    "food": Column("food", ("type of food", "cuisine", "kind of food")),
    "type": Column("venue type", ("type of venue",)),
    "near": Column("nearby places"),
    "hasinternet": YesNoColumn("internet access", ("internet connection", "internet")),
    "childrenallowed": YesNoColumn("children allowed"),
    "hastv": YesNoColumn("television", ("tv",)),
}
SLOTS = tuple(FIELDS)
PRIOR, BROAD, ACTIVE, COLD, SHUFFLE = (
    "prior_policy",
    "broad_with_anchor",
    "keyed",
    "no_anchor",
    "distractor_anchor",
)


def literal(value):
    if isinstance(value, list):
        return ", ".join(value)
    return {"true": "yes", "false": "no"}.get(value, value or "")


def padded(value):
    return " " + normalized(value) + " "


class Catalog:
    def __init__(self, rows):
        self.book = RecordBook(
            tuple(FIELDS.values()), [tuple(literal(r.get(k)) for k in SLOTS) for r in rows]
        )
        self.raw = tuple(tuple(padded(v) for v in row) for row in self.book.rows)
        self.names = {row[0]: i for i, row in enumerate(self.raw)}
        if len(self.names) != len(self.raw):
            raise ValueError("Ambiguous names")
        self.anchors = tuple(lookup_reference(self.book, 0, row[0]) for row in self.book.rows)
        self.render = tuple(
            Turn(
                "user",
                " | ".join(
                    f"{field.name} = {v}" for field, v in zip(self.book.columns, row, strict=True) if v
                ),
            )
            for row in self.book.rows
        )

    def named(self, text):
        tokens = padded(text)
        hits = [i for name, i in self.names.items() if name in tokens]
        return hits[0] if len(hits) == 1 else None

    def reference(self, turn):
        if not turn.requested or not turn.requested <= FIELDS.keys() or not turn.response:
            return None
        indices = tuple(SLOTS.index(k) for k in sorted(turn.requested))
        tokens = padded(turn.response)
        matched = [
            i for i, row in enumerate(self.raw) if all(row[j].strip() and row[j] in tokens for j in indices)
        ]
        named = [i for name, i in self.names.items() if name in tokens]
        if len(named) > 1:
            return None
        if named:
            matched = [i for i in matched if i in named]
        return matched[0] if len(matched) == 1 else None


def old_answer(catalog, index, prompt, text):
    context = [Turn("assistant", prompt)]
    if index is not None:
        context.insert(0, catalog.render[index])
    return existing(text, context)


def call(arm, catalog, index, prompt, text, alts):
    if arm == PRIOR:
        return old_answer(catalog, index, prompt, text)
    state = None
    if index is not None and arm != COLD:
        row = (index + 1) % len(catalog.anchors) if arm == SHUFFLE else index
        state = catalog.anchors[row]
    if arm == BROAD:
        return plan_records(text, book=catalog.book, state=state, alternatives=alts)
    return plan_lookup(text, book=catalog.book, key=0, state=state, alternatives=alts)


def score(result, asked, gold):
    if result is None:
        return "deferred", False
    if result.action != "answer":
        return result.action, False
    if not asked:
        return "no_request", False
    actual = {SLOTS[j] for _, j in result.cells}
    if actual != asked:
        return "partial" if actual < asked else "extra" if actual > asked else "wrong_field", False
    if gold is None:
        return "exact_fields_unverified_row", True
    if {i for i, j in result.cells} == {gold}:
        return "verified", True
    return "wrong_row", True


def summarize(result, asked, gold):
    status, exact = score(result, asked, gold)
    return {
        "n": 1,
        "answer": int(bool(result and result.action == "answer")),
        "exact_fields": int(exact),
        status: 1,
    }


def observed_pairs(result, old, key):
    before = old.get(key, 0)
    after = result.get(key, 0)
    return Counter(gain=int(after > before), loss=int(after < before), n=1)


def aliases():
    sources = source()
    for file in (
        Path(__file__),
        Path(__file__).with_name("reasoning_dialogue_sources.py"),
        ROOT / "src/inkling_duplex/reasoning_lookup.py",
    ):
        sources[file.name] = digest(file)
    return sources


def report(phase):
    data = schema(3)["dbase"]["venues"]
    start = perf_counter_ns()
    catalog = Catalog(data)
    preparation = (perf_counter_ns() - start) / 1000
    development = (
        {normalized(t.manual) for d in collect("dstc3_seed") for t in d} if phase == "test" else set()
    )
    splits = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    elapsed = defaultdict(lambda: defaultdict(list))
    anchor_time = []
    base = Counter()
    observed = defaultdict(lambda: defaultdict(list))
    rng = random.Random(2491)
    error_types = defaultdict(Counter)
    unique = set()
    for d in collect("dstc3_test" if phase == "test" else "dstc3_seed"):
        base["dialogs"] += 1
        joint = defaultdict(lambda: defaultdict(Counter))
        for t in d:
            start = perf_counter_ns()
            index = catalog.named(t.prompt)
            anchor_time.append(perf_counter_ns() - start)
            gold = catalog.reference(t)
            asked = t.requested
            base.update(
                turns=1,
                requests=bool(asked),
                anchored=index is not None,
                reference=gold is not None,
                anchored_requests=bool(asked and index is not None),
                joint=gold is not None and index is not None,
                anchor_mismatch=gold is not None and index is not None and gold != index,
                no_live=not t.live,
                only_one_live=len(t.live) == 1,
            )
            types = ["requests" if asked else "controls"]
            if gold is not None:
                types.append("independent_reference")
            if asked and normalized(t.manual) not in development:
                types.append("unseen_request_wording")
                if normalized(t.manual) not in unique:
                    types.append("first_unseen_wording")
                    unique.add(normalized(t.manual))
            if asked and index is not None:
                types.append("anchored_requests")
            for mode in MODES:
                text, alts = t.hypotheses(mode)
                arms = [ACTIVE, COLD, SHUFFLE, BROAD]
                if mode != MODES[2]:
                    arms.append(PRIOR)
                rng.shuffle(arms)
                turns = {}
                for arm in arms:
                    start = perf_counter_ns()
                    result = call(arm, catalog, index, t.prompt, text, alts)
                    elapsed[mode][arm].append(perf_counter_ns() - start)
                    if arm == PRIOR:
                        direct = bool(result.direct_reply)
                        match = False
                        if direct and gold is not None:
                            answer = padded(result.direct_reply)
                            match = all(catalog.raw[gold][SLOTS.index(k)] in answer for k in asked)
                        stats = {
                            "n": 1,
                            "direct_any_action": int(direct),
                            "contains_verified_values": int(match),
                        }
                    else:
                        stats = summarize(result, asked, gold)
                        if arm == ACTIVE and stats["answer"] and not stats["exact_fields"]:
                            fields = " ".join(sorted(SLOTS[j] for _, j in result.cells))
                            error_types[mode][" ".join(sorted(asked)) + " -> " + fields] += 1
                    for name in types:
                        splits[mode][name][arm].update(stats)
                    turns[arm] = stats
                if asked:
                    joint[mode]["exact_fields"].update(
                        observed_pairs(turns[ACTIVE], turns[BROAD], "exact_fields")
                    )
                if gold is not None:
                    joint[mode]["verified"].update(observed_pairs(turns[ACTIVE], turns[BROAD], "verified"))
        for mode, metrics in joint.items():
            for k, stats in metrics.items():
                observed[mode][k].append(stats)
    pairs = defaultdict(dict)
    for mode, metrics in observed.items():
        for k, values in metrics.items():
            agg = Counter()
            for v in values:
                agg.update(v)
            pairs[mode][k] = {
                **agg,
                "clusters": len(values),
                "delta_pp_95": interval([(v["n"], v["gain"] - v["loss"]) for v in values]),
            }
    return {
        "protocol": digest(PROTOCOL),
        "phase": phase,
        "source": aliases(),
        "summary": base,
        "groups": splits,
        "keyed_vs_broad": pairs,
        "field_errors": error_types,
        "timing_us": {
            mode: {arm: describe_us(times) for arm, times in arms.items()} for mode, arms in elapsed.items()
        },
        "anchor_us": describe_us(anchor_time),
        "catalog_build_us": round(preparation, 3),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("development", "test"), required=True)
    p.add_argument("--fetch", action="store_true", required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = report(args.phase)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(result["summary"])
    for mode, d in result["groups"].items():
        print(
            mode,
            d["requests"][ACTIVE],
            d["controls"][ACTIVE],
            result["keyed_vs_broad"][mode],
            result["timing_us"][mode][ACTIVE],
        )


if __name__ == "__main__":
    main()
