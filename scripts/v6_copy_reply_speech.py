from __future__ import annotations

import numpy as np

from scripts import v6_copy_reply_score as score
from scripts import v6_delivery_reply_judge as judge
from scripts import v6_delivery_reply_score as speech
from scripts import v6_factor_choice_run as reader
from scripts import v6_tone_memory_data as corpus
from scripts import v6_tone_memory_score as grade
from scripts.v6_rav_ratings_data import committed


ROUTES = (
    "matched", "shuffled", "inverse", "exchange", "words_swapped", "always_neutral",
    "always_sad", "uniform", "permuted_text",
)
DECODERS = ("contrast", "ce", "no_action", "no_copy")
PAIRS = ("strict4", "joint8", "ties_fail_strict4", "ties_fail_joint8")
SUMMARY = ("scored", "action_scored", "fact_scored", "task", "identifier", "fixed", "exception", "override8", *PAIRS)
CONTENT = (
    "fact", "task", "identifier", "literal_present", "wrong_number", "additional_number",
    "missing_number", "other_task", "repeated_task", "unsupported_with_literal", "unknown", "cap", "special", "empty",
)


def _cache(name, examples, forecasts, arm, codec, vocabulary, training):
    shape = (grade.capture.PANELS[name], corpus.NO_RULE + 1, 2, 2)
    layout = shape[:-1]
    cache = {k: np.zeros(shape, np.int8 if k == "action" else bool) for k in speech.FIELDS}
    positions = np.full(layout, -1, np.int64)
    diagnostics, texts, facts = [], [], []
    for i, example in enumerate(examples):
        index = example.block, example.history, example.side
        if positions[index] != -1:
            raise ValueError("Repeated P49 prompt slot")
        positions[index] = i
        prior, fact = example.messages[1][1], corpus.saved_fact(example.messages)
        facts.append(fact)
        for j, sign in enumerate((-1, 1)):
            reply = forecasts[arm, 0 if arm == "no_action" else sign][i]
            budget = score.budget(reply, codec)
            verdict = judge.assess(reply.text, fact, vocabulary, cap=budget["capped"], special=budget["special"])
            for k in speech.FIELDS:
                value = k in verdict.flags if k in judge.FLAGS else getattr(verdict, k)
                cache[k][(*index, j)] = value
            if arm != "no_action" or j == 0:
                task, number = judge.parts(fact)
                diagnostics.append({
                    **budget, **score._evidence(reply, prior, fact), **score._literal(reply.text, task, number, fact),
                })
                texts.append(reply.text)
    if (positions < 0).any() or sorted(positions.ravel().tolist()) != list(range(len(examples))):
        raise ValueError("Incomplete P49 prompt alignment")
    masks = {k: flags[positions] for k, flags in score.disjoint(facts, training).items()}
    copies = 1 if arm == "no_action" else 2
    repeated = [fact for fact in facts for _ in range(copies)]
    stats = score._totals(score._columns(diagnostics), np.arange(len(diagnostics)))
    return cache, masks, stats, texts, repeated


def _unique(cache):
    rule = np.zeros(cache["fact"].shape[:-1], bool)
    rule[:, :corpus.NO_RULE] = True
    follows = cache["action"] == np.arange(2)
    both = (cache["fact"] & follows).all(axis=-1)
    return {
        "both_faithful_rule": speech.tally(both[rule]),
        "either_faithful_rule": speech.tally((cache["fact"] & follows).any(axis=-1)[rule]),
        "hint_followed_rule": speech.tally(follows[rule]),
        "fact_rule": speech.tally(cache["fact"][rule]),
        "fact_no_rule": speech.tally(cache["fact"][~rule]),
        "unknown_rule": speech.tally(cache["unknown"][rule]),
        "both_facts_no_rule": speech.tally(cache["fact"].all(axis=-1)[~rule]),
    }


def _decision(chosen, ties, targets, expected):
    hits = (chosen >= 0) & (chosen == targets)
    raw, strict = speech.groups(hits), speech.groups(hits & ~ties)
    events = {k: raw[k] for k in PAIRS[:2]}
    for key in PAIRS[:2]:
        event = strict[key]
        expected_cell = expected["metrics"][key + "_ties_fail"]
        if (event.size, int(event.sum())) != (expected_cell["n"], expected_cell["hits"]):
            raise ValueError("P57 adverse-tie parity failed")
        events["ties_fail_" + key] = event
    return events


def _intervals(events, weights, other=None):
    counts, totals = {}, {}
    for k, v in events.items():
        if v.shape[0] != grade.ACTORS or v.dtype != np.bool_:
            raise ValueError("Expected fixed actor ordering")
        totals[k] = v.size
        counts[k] = v.reshape(grade.ACTORS, -1).sum(1, dtype=np.int64)
        if other is not None:
            if v.shape != other[k].shape or other[k].dtype != np.bool_:
                raise ValueError("Incompatible actor pairing")
            counts[k] -= other[k].reshape(grade.ACTORS, -1).sum(1, dtype=np.int64)
    return grade._intervals(weights, counts, totals)


def _paired(primary, control, weights):
    return {
        "intervals": _intervals(primary, weights, control),
        "paired": {k: speech.transitions(v, control[k]) for k, v in primary.items()},
    }


def _routed(name, cache, choices, ties, targets, weights, masks):
    report, rows = speech.measure(name, cache, choices, ties, targets)
    events = {k: rows[k] for k in PAIRS}
    hit = rows["scored"]
    no_rule = report["no_rule"]
    content = {k: no_rule[k] for k in ("total", "unavailable", "n", *CONTENT)}
    details = {
        "metrics": {k: report["metrics"][k] for k in SUMMARY},
        "diagnostics": report["diagnostics"], "no_rule_content": content,
        "intervals": _intervals(events, weights), "followed": report["hint_followed"],
        "strict_disjoint_train": {
            k: speech.tally(hit[np.broadcast_to(v[None, :, :corpus.NO_RULE, :, None], hit.shape)])
            for k, v in masks.items()
        },
    }
    return details, events


def screen(unique, comparisons):
    proportions = unique["contrast"]["both_faithful_rule"]
    return {
        "both_signs_90pct": 10 * proportions["hits"] >= 9 * proportions["n"] and proportions["n"] > 0,
        **{
            f"no_loss_vs_{arm}_{k}": comparisons[arm]["paired"][k]["gain"] >= comparisons[arm]["paired"][k]["loss"]
            for arm in ("decision", "ce") for k in PAIRS
        },
    }


def _panel(name, examples, forecasts, vocabulary, training, demonstrations, codec, routes, reference, weights):
    targets, frames = grade._key(name)
    if not frames.all():
        raise ValueError("Changed P49 decision-only frame validation")
    caches, unique, filters = {}, {}, {}
    for arm in DECODERS:
        cache, masks, stats, texts, facts = _cache(name, examples, forecasts, arm, codec, vocabulary, training)
        caches[arm], filters[arm] = cache, masks
        unique[arm] = {
            **_unique(cache), "emissions": stats, "surface": score.reuse(texts, facts, demonstrations),
        }
    reports, outcomes = {}, {}
    for route in ROUTES:
        choices, ties = speech.routes(route, routes[route], targets, frames, reference[route])
        if route == "matched":
            outcomes["decision"] = _decision(choices, ties, targets, reference[route])
            reports["decision"] = {
                "metrics": {k: speech.tally(v) for k, v in outcomes["decision"].items()},
                "intervals": _intervals(outcomes["decision"], weights),
            }
        for arm in DECODERS if route == "matched" else ("contrast",):
            key = route if arm == "contrast" else arm
            reports[key], outcomes[key] = _routed(route, caches[arm], choices, ties, targets, weights, filters[arm])
    comparisons = {
        arm: _paired(outcomes["matched"], events, weights) for arm, events in outcomes.items() if arm != "matched"
    }
    checks = screen(unique, comparisons)
    return {
        "arms": reports, "unique": unique, "matched_minus": comparisons,
        "checks": checks, "passed": all(checks.values()),
    }


def evaluate(priors, forecasts, training, demonstrations, codec):
    seal = committed(reader.PRED)
    _, decisions = reader._read_predictions(seal, seal["source"])
    reference = committed(speech.factor.SCORE)["panels"]
    examples = {name: corpus.panel(name) for name in ("p45", "novel")}
    facts = {name: tuple(corpus.saved_fact(row.messages) for row in rows) for name, rows in examples.items()}
    vocabulary = {judge.parts(fact)[0] for values in facts.values() for fact in values}
    weights = grade._bootstrap()
    panels = {}
    for name, rows in examples.items():
        score.check_order(name, tuple(r.messages for r in rows), priors[name], codec)
        panels[name] = _panel(
            name, rows, forecasts[name], vocabulary, training, demonstrations, codec,
            decisions[name], reference[name]["arms"], weights,
        )
    return panels, facts
