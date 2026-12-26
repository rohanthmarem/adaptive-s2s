from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter_ns

from benchmark_reasoning import ROOT, describe_us, digest
from benchmark_reasoning_lookup import (
    ACTIVE,
    BROAD,
    SLOTS,
    Catalog,
    aliases,
    call,
    score,
)
from reasoning_dialogue_sources import (
    MODES,
    PROTOCOL,
    collect,
    interval,
    normalized,
    schema,
)

from inkling_duplex.reasoning_followup import plan_followup

RESTRICTED, SPOKEN = "guard_without_disfluencies", "guard"
ARMS = (BROAD, ACTIVE, RESTRICTED, SPOKEN)
TRANSFER = PROTOCOL.with_name("dialogue_transfer_protocol.json")


def inference(arm, catalog, index, text, alternatives, selectable):
    if arm in (ACTIVE, BROAD):
        return call(arm, catalog, index, "", text, alternatives)
    state = catalog.anchors[index] if index is not None else None
    return plan_followup(
        text,
        book=catalog.book,
        key=0,
        state=state,
        selectable=selectable,
        alternatives=alternatives,
        allow_disfluencies=arm == SPOKEN,
    )


def statuses(p, t, gold):
    label, exact = score(p, t.requested, gold)
    answer = bool(p and p.action == "answer")
    return Counter(
        turns=1,
        requests=bool(t.requested),
        reference=gold is not None,
        answer=answer,
        exact_fields=exact,
        wrong_fields=answer and bool(t.requested) and not exact,
        no_request=answer and not t.requested,
        answered_reference=answer and gold is not None,
        verified=label == "verified",
        wrong_row=label == "wrong_row",
        clarification=label == "clarify",
        unavailable=label == "unavailable",
    )


def observed(splits):
    return {normalized(t.manual) for s in splits for d in collect(s) for t in d if t.requested}


def report(phase):
    if phase == "development":
        split = "dstc2_dev"
        visible = set()
    elif phase == "diagnostic":
        split = "dstc3_test"
        visible = observed(["dstc3_seed"])
    else:
        split = "dstc2_test"
        visible = observed(["dstc3_seed", "dstc3_test", "dstc2_dev"])
    data = schema(3)
    catalog = Catalog(data["dbase"]["venues"])
    selectable = tuple(SLOTS.index(k) for k in data["ontology"]["informable"] if k in SLOTS)
    counts = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    timings = defaultdict(lambda: defaultdict(list))
    on_context = defaultdict(list)
    changes = defaultdict(lambda: defaultdict(list))
    summary = Counter()
    seen = set()
    order = list(ARMS)
    rng = random.Random(15208)
    overlap = defaultdict(Counter)
    for dialogue in collect(split):
        summary["dialogues"] += 1
        local = defaultdict(lambda: defaultdict(Counter))
        for t in dialogue:
            index = catalog.named(t.prompt)
            gold = catalog.reference(t)
            summary.update(
                turns=1,
                requested=bool(t.requested),
                reference=gold is not None,
                with_anchor=index is not None,
                joint=index is not None and gold is not None,
                prior_response_disagrees=gold is not None and index is not None and gold != index,
            )
            groups = ["all"]
            literal = normalized(t.manual)
            if t.requested and literal not in visible:
                groups.append("unseen_request_wording")
                if literal not in seen:
                    seen.add(literal)
                    groups.append("unique_unseen_request_wording")
            paired = {}
            for mode in MODES:
                text, alts = t.hypotheses(mode)
                current = {}
                rng.shuffle(order)
                for arm in order:
                    start = perf_counter_ns()
                    p = inference(arm, catalog, index, text, alts, selectable)
                    elapsed = perf_counter_ns() - start
                    timings[mode][arm].append(elapsed)
                    if arm == SPOKEN and index is not None:
                        on_context[mode].append(elapsed)
                    stats = statuses(p, t, gold)
                    for group in groups:
                        counts[mode][group][arm].update(stats)
                    current[arm] = stats
                    paired[mode, arm] = stats["verified"]
                for k, eligible in (
                    ("exact_fields", bool(t.requested)),
                    ("verified", gold is not None),
                    ("no_request", not t.requested),
                ):
                    if eligible:
                        prior = current[ACTIVE][k]
                        after = current[SPOKEN][k]
                        local[mode][k].update(n=1, gain=after > prior, loss=after < prior)
            if gold is not None:
                for arm in ARMS:
                    manual, live = paired[MODES[0], arm], paired[MODES[1], arm]
                    overlap[arm].update(
                        manual_only=manual and not live,
                        live_only=live and not manual,
                        both=manual and live,
                        neither=not (manual or live),
                    )
        for mode, items in local.items():
            for metric, v in items.items():
                changes[mode][metric].append(v)
    comparisons = defaultdict(dict)
    for mode, items in changes.items():
        for metric, pairs in items.items():
            total = Counter()
            for item in pairs:
                total.update(item)
            comparisons[mode][metric] = {
                **total,
                "calls": len(pairs),
                "delta_pp_95": interval([(v["n"], v["gain"] - v["loss"]) for v in pairs]),
            }
    paths = [Path(__file__), ROOT / "src/inkling_duplex/reasoning_followup.py"]
    return {
        "protocol": digest(PROTOCOL),
        "transfer_protocol": digest(TRANSFER),
        "source": {**aliases(), **{p.name: digest(p) for p in paths}},
        "phase": phase,
        "split": split,
        "seen_request_forms": len(visible),
        "selectable": [SLOTS[i] for i in selectable],
        "summary": summary,
        "counts": counts,
        "overlap_of_verified": overlap,
        "guard_minus_keyed": comparisons,
        "timing_us": {m: {a: describe_us(v) for a, v in d.items()} for m, d in timings.items()},
        "guard_with_anchor_us": {m: describe_us(v) for m, v in on_context.items()},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("development", "diagnostic", "test"), required=True)
    p.add_argument("--fetch", action="store_true", required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = report(args.phase)
    if args.output:
        args.output.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(result["summary"])
    for mode, d in result["counts"].items():
        print(
            mode,
            {
                a: tuple(d["all"][a][k] for k in ("answer", "exact_fields", "no_request", "verified"))
                for a in ARMS
            },
            result["timing_us"][mode][SPOKEN],
        )


if __name__ == "__main__":
    main()
