from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from statistics import fmean

import numpy as np

from scripts.reasoning_direct_store import require
from scripts.reasoning_first_action import NativeFloor, replay
from scripts.reasoning_first_data import EVENTS, HZ, clocks, due, matched, voiced_frames
from scripts.reasoning_first_model import Components, softmax

ARMS = ("text", "cheap", "full")
CONTROLS = ("zero", "current_swap", "slot_swap", "history_swap")


def _play_row(head, row, context, speech, cooldown, offset):
    n = row["frames"]
    frames, ticks = speech
    record = {}

    def predict(text, silence):
        require(text == row["text"] and silence == 0.224, "Unexpected callback")
        args = text, row["role"], n, context
        if arm == "text":
            scores = head.text_logits(*args)
        else:
            parts = head.components(*args, frames, ticks if arm == "full" else None)
            scores = parts.combine(arm)
            if arm == "full":
                values["parts"] = parts
        values["scores"] = scores
        return softmax(scores)

    for arm in ARMS[offset:] + ARMS[:offset]:
        values = {}
        previous = due(n) / HZ - cooldown[arm] / HZ
        event = replay(row["text"], voiced_frames(n), NativeFloor(predict), last_backchannel=previous)
        record[arm] = asdict(event) | dict(previous=previous)
        if event.emission is None:
            require(not values, "Vote without emission")
            continue
        record[arm]["scores"] = values["scores"].tolist()
        if arm == "full":
            record["parts"] = {k: v.tolist() for k, v in vars(values["parts"]).items()}
        if event.emission == "backchannel":
            cooldown[arm] = 0
    require(len({record[arm]["vote"] is None for arm in ARMS}) == 1, "Trigger asymmetry")
    if "parts" in record:
        zero = unpack(record).combine("zero")
        require(np.array_equal(zero, record["cheap"]["scores"]), "Zero and cheap disagree")
    return record


def unpack(entry):
    return Components(**{k: np.array(v) for k, v in entry["parts"].items()})


def play(head, rows, contexts, samples, ordering):
    indexed = {row["id"]: (row, prior) for row, prior in zip(rows, contexts, strict=True)}
    require(len(indexed) == len(rows) and set(indexed) == set(samples), "Mismatched replay inputs")
    outputs = {}
    seen = set()
    for sequence in ordering:
        require(sequence, "Empty order")
        cooldown = dict.fromkeys(ARMS, 10 * HZ)
        owner = None
        for i, (key, elapsed) in enumerate(sequence):
            require(key in indexed and key not in outputs, "Duplicate or unknown event")
            row, prior = indexed[key]
            identity = row["dialogue"], row["speaker"], row["role"]
            require(type(elapsed) is int and (elapsed == 0 if i == 0 else elapsed > 0), "Disordered callback")
            if i == 0:
                require(identity not in seen, "Cooldown reset")
                seen.add(identity)
                owner = identity
            require(owner == identity, "Actor changed within sequence")
            for arm in ARMS:
                cooldown[arm] += elapsed
            outputs[key] = _play_row(head, row, prior, samples[key], cooldown, len(outputs) % len(ARMS))
    return outputs


def replay_control(arm, row, record, other):
    if "parts" not in record or "parts" not in other:
        return None
    scores = unpack(record).combine(arm, unpack(other))
    state = record["cheap" if arm == "zero" else "full"]
    event = replay(row["text"], voiced_frames(row["frames"]), NativeFloor(lambda *_: softmax(scores)),
                   last_backchannel=state["previous"])
    if arm == "zero":
        require(np.array_equal(scores, state["scores"]) and state["emission"] == event.emission, "Zero mismatch")
    return asdict(event) | dict(callback_ns=state["callback_ns"], scores=scores.tolist())


def assess(row, event, timing):
    match = timing["status"] == row["status"] and timing["gap"] is not None
    gap = timing["gap"] if match else None
    trigger = event is not None and event["emission"] is not None
    emitted = trigger and event["emission"] == row["event"]
    native, natural = clocks(row["frames"], gap, event["callback_ns"] if trigger else 0)
    return dict(trigger=trigger, emitted=emitted, native=trigger and native == "met",
                natural=trigger and natural == "met", reachable=trigger and match and natural != "early",
                gap_status=natural, late=trigger and (native == "late" or natural == "late"),
                suppression=trigger and event["reason"] == "cooldown",
                action=event["emission"] if trigger else "missing", status=timing["status"],
                target=row["event"], aligned=match)


def correct(item):
    return item["emitted"] and item["native"] and item["natural"]


def pair_counts(pairs, cases):
    def both(predicate):
        return sum(all(predicate(cases[key]) for key in pair) for pair in pairs)

    return dict(pairs=len(pairs), both_triggered=both(lambda v: v["trigger"]),
                both_reachable=both(lambda v: v["reachable"]),
                both_emitted_correct=both(lambda v: v["emitted"]),
                both_native_correct=both(lambda v: v["emitted"] and v["native"]),
                both_natural_correct=both(lambda v: v["emitted"] and v["natural"]),
                both_on_time_correct=both(correct))


def counts(cases):
    all_rows = list(cases.values())
    eligible = [x for x in all_rows if x["target"]]
    continuations = [x for x in eligible if x["target"] == "hold"]
    responses = [x for x in eligible if x["target"] != "hold"]
    return dict(n=len(all_rows), observed=len(eligible), unscorable=len(all_rows) - len(eligible),
                no_trigger=sum(not x["trigger"] for x in all_rows),
                by_action=dict(Counter(x["action"] for x in all_rows)),
                by_target=dict(Counter(x["target"] for x in eligible)),
                by_natural_clock=dict(Counter(x["gap_status"] for x in eligible)),
                emissions=dict(Counter(x["target"] + "/" + x["action"] for x in eligible)),
                raw_correct=sum(x["emitted"] for x in eligible), correct_by_both=sum(map(correct, eligible)),
                suppressed=sum(x["suppression"] for x in all_rows), late=sum(x["late"] for x in eligible),
                missing_alignment=sum(not x["aligned"] for x in eligible),
                native_late=sum(x["trigger"] and not x["native"] for x in all_rows),
                false_endpoint_on_continuation=sum(x["action"] == "endpoint" for x in continuations),
                false_backchannel=sum(x["action"] == "backchannel" and x["target"] != "backchannel" for x in eligible),
                missed_response=sum(x["action"] in ("hold", "missing") for x in responses),
                response_missed_deadline_or_wrong=sum(not correct(x) for x in responses))


def duration_report(outputs):
    result = {}
    for arm in ARMS:
        ns = [item[arm]["callback_ns"] for item in outputs.values() if item[arm]["emission"]]
        require(ns, "No measurable callbacks")
        result[arm] = dict(n=len(ns), mean_ms=fmean(ns) / 1e6,
                           quantiles_ms=dict(zip(("p50", "p95", "p99", "max"),
                                                 (np.percentile(ns, [50, 95, 99, 100]) / 1e6).tolist(), strict=True)))
    return result


def evaluate(rows, outputs, timings):
    indexed = {r["id"]: r for r in rows}
    require(len(rows) == len(indexed) and set(indexed) == set(timings), "Clock mismatch")
    expected = {k for k, value in timings.items() if value["status"] != "missing_correspondence"}
    require(set(outputs) == expected, "Invalid replay coverage")
    pairs = matched(rows)
    require(len(pairs) == 32, "Primary support changed")
    groups = sorted({r["group"] for r in rows})
    require(len(groups) == 4, "Unexpected dev groups")
    cases = {arm: {k: assess(r, outputs.get(k, {}).get(arm), timings[k]) for k, r in indexed.items()} for arm in ARMS}
    report = dict(n=len(rows), clock_counts=dict(Counter(t["status"] for t in timings.values())),
                  excluded=dict(Counter(r["status"] for r in rows if not r["event"])),
                  callback=duration_report(outputs), observed={arm: counts(v) for arm, v in cases.items()})
    for arm in CONTROLS:
        cases[arm] = {}
        for a, b in pairs:
            for source, donor in ((a, b), (b, a)):
                row = indexed[source]
                event = replay_control(arm, row, outputs.get(source, {}), outputs.get(donor, {}))
                cases[arm][source] = assess(row, event, timings[source])
    report["primary"] = {arm: pair_counts(pairs, v) for arm, v in cases.items()}
    report["paired_changes_from_full"] = {
        arm: sum(cases["full"][k]["action"] != v["action"] for k, v in cases[arm].items()) for arm in CONTROLS
    }
    report["actors"] = len({indexed[a]["speaker"] for a, _ in pairs})
    report["surfaces"] = len({indexed[a]["text"] for a, _ in pairs})
    report["same_dialogue"] = sum(indexed[a]["dialogue"] == indexed[b]["dialogue"] for a, b in pairs)
    close = matched(rows, 1.25)
    report["duration_matched"] = {arm: pair_counts(close, cases[arm]) for arm in ARMS}
    report["group_deletions"] = []
    for group in groups:
        remaining = [(a, b) for a, b in pairs if group not in (indexed[a]["group"], indexed[b]["group"])]
        report["group_deletions"].append({arm: pair_counts(remaining, cases[arm]) for arm in ARMS})
    report["delta_pairs"] = report["primary"]["full"]["both_on_time_correct"] - report["primary"]["cheap"]["both_on_time_correct"]
    return report
