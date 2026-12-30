from __future__ import annotations

from dataclasses import replace

import numpy as np

from scripts import v6_copy_reply_score as base
from scripts import v6_copy_reply_speech as speech
from scripts import v6_delivery_reply_score as delivery
from scripts import v6_span_reply_lattice as lattice
from scripts.v6_rav_ratings_data import committed


ORIGINAL = {"p63_contrast": "contrast", "p63_ce": "ce"}
SELECTORS = ("span", "no_gap", "no_lexical", *ORIGINAL)


def combine(fresh, legacy):
    return fresh | {
        (arm, sign): legacy[old, sign] for arm, old in ORIGINAL.items() for sign in (-1, 1)
    }


def _gaps(path):
    return sum(b != a + 1 for a, b in zip(path, path[1:]))


def selection_audit(priors, facts, forecasts, strata):
    sizes, gold = [], []
    for text, fact in zip(priors, facts, strict=True):
        tokens = base.model.tokens((text,))
        sizes.append(len(tokens))
        gold.append(base.teacher.align(tokens, fact))

    def reachable(path, size, arm):
        if arm in ORIGINAL:
            return True
        try:
            pieces = lattice.segments(path, size)
        except ValueError:
            return False
        return arm != "no_gap" or len(pieces) < 2

    result = {}
    for arm in SELECTORS:
        flags = []
        for n, target, a, b in zip(sizes, gold, forecasts[arm, -1], forecasts[arm, 1], strict=True):
            path = a.selected
            if b.selected != path:
                raise ValueError("Reader sign changed the selected evidence")
            gaps, required = _gaps(path), _gaps(target) > 0
            enabled = n >= 3 and arm != "no_gap"
            if not reachable(path, n, arm):
                raise ValueError("Selector emitted an illegal path")
            flags.append({
                "structurally_gap_eligible": n >= 3, "gap_enabled": enabled,
                "gold_requires_gap": required, "gold_reachable": reachable(target, n, arm),
                "selected_gap": gaps > 0, "multiple_gaps": gaps > 1, "gaps": gaps,
                "selected_null": not path, "exact_evidence": path == target,
                "gap_required_exact": required and path == target,
                "false_null": bool(target) and not path, "false_copy": not target and bool(path),
            })
        columns = base._columns(flags)
        result[arm] = {}
        for label, indices in strata.items():
            ix = np.asarray(indices, np.intp).ravel()
            if not len(ix) or ix.min() < 0 or ix.max() >= len(gold) or len(set(ix)) != len(ix):
                raise ValueError("Invalid selector audit stratum")
            totals = base._totals(columns, ix)
            totals["null_rate"] = totals["selected_null"] / totals["rows"]
            result[arm][label] = totals
    return result


def text_screen(arms, deltas):
    mapped = {"contrast": arms["span"], "ce": arms["p63_ce"], "p46": arms["p46"]}
    checks = base._screen(mapped, {"ce": deltas["p63_ce"], "p46": deltas["p46"]})
    current = arms["span"]["groups"]
    checks["neither_nondecreasing_vs_contrast"] = (
        current["neither"]["strict"] >= arms["p63_contrast"]["groups"]["neither"]["strict"]
    )
    for arm in ORIGINAL:
        checks["saved_lower95_vs_" + arm] = deltas[arm]["rows"]["low"] > 0
        checks["fewer_extra_vs_" + arm] = current["saved"]["extra_number"] < arms[arm]["groups"]["saved"]["extra_number"]
    return checks


def text_panel(priors, outputs, training, examples, codec, old):
    from scripts import v6_step_pointer_inputs as challenge

    prompts, keys = base.data.blind(), base.data.dev_key()
    base.check_order("p46", prompts, priors, codec)
    groups = base.p46._layout(prompts, keys)
    ask, texts, baseline = base._baseline(keys, groups, codec)
    facts = tuple(k.fact for k in keys)
    filters = base.disjoint(facts, training)
    values = {"p46": baseline}
    arms = {"p46": base._tally_arm(baseline, groups, filters) | {"surface": base.reuse(texts, facts, examples)}}
    mapped = outputs | {("contrast", s): outputs["span", s] for s in (-1, 1)}
    for name in (*SELECTORS, "no_copy", "no_action", "invert_action", "swap"):
        replies = base._candidates(mapped, ask, name)
        visible, labels, masks, expected = priors, keys, filters, facts
        if name == "swap":
            visible = tuple(base.capture.swap(t) for t in priors)
            labels = tuple(replace(k, numbers=k.numbers[::-1]) for k in keys)
            expected = tuple(k.fact for k in labels)
            masks = base.disjoint(expected, training)
        values[name] = base._columns([
            base._row(r, t, k, codec) for r, t, k in zip(replies, visible, labels, strict=True)
        ])
        arms[name] = base._tally_arm(values[name], groups, masks)
        arms[name]["surface"] = base.reuse([r.text for r in replies], expected, examples)
    for arm, original in {"p46": "p46", **ORIGINAL}.items():
        if arms[arm] != old["arms"][original]:
            raise ValueError("P46 same-sample baseline mismatch")
    saved = groups["saved"]
    draws = np.random.Generator(np.random.PCG64(296461)).integers(0, 32, (10000, 32))
    current = values["span"]["strict"][saved]
    comparisons = {
        k: base.paired(current, v["strict"][saved], draws) for k, v in values.items() if k != "span"
    }
    checks = text_screen(arms, comparisons)
    d38 = base._d38(prompts, keys, groups, values["span"], codec)
    for report in d38.values():
        report["span"] = report.pop("contrast")
    states = {k: np.flatnonzero([row.state == k for row in keys]) for k in ("first", "second")}
    strata = groups | states | {"d38_" + k: v for k, v in challenge.selection(prompts).items()}
    return {
        "arms": arms, "saved_span_minus": comparisons, "reader_correct_saved": old["reader_correct_saved"],
        "saved_joint_strict_with_swapped_values": base._tally(current & values["swap"]["strict"][saved]),
        "swap_audit": base._swap_checks(mapped), "selector": selection_audit(priors, facts, outputs, strata),
        "d38": d38, "checks": checks, "passed": all(checks.values()),
    }


def speech_panel(name, rows, examples, outputs, codec, vocabulary, training, demonstrations, routes, reference, weights, old):
    targets, frames = speech.grade._key(name)
    if not frames.all():
        raise ValueError("Changed speech action frame inventory")
    caches, unique, filters, reports, outcomes = {}, {}, {}, {}, {}
    for arm in (*SELECTORS, "no_action", "no_copy"):
        cache, masks, stats, texts, repeated = speech._cache(name, examples, outputs, arm, codec, vocabulary, training)
        caches[arm], filters[arm] = cache, masks
        unique[arm] = {
            **speech._unique(cache), "emissions": stats,
            "surface": base.reuse(texts, repeated, demonstrations),
        }
    for route in speech.ROUTES:
        choices, ties = delivery.routes(route, routes[route], targets, frames, reference[route])
        if route == "matched":
            events = speech._decision(choices, ties, targets, reference[route])
            outcomes["decision"] = events
            reports["decision"] = {
                "metrics": {k: delivery.tally(v) for k, v in events.items()},
                "intervals": speech._intervals(events, weights),
            }
        for arm in caches if route == "matched" else ("span",):
            key = route if arm == "span" else arm
            reports[key], outcomes[key] = speech._routed(route, caches[arm], choices, ties, targets, weights, filters[arm])
    for arm, original in ORIGINAL.items():
        matched = "matched" if original == "contrast" else original
        if reports[arm] != old["arms"][matched] or unique[arm] != old["unique"][original]:
            raise ValueError("Speech same-sample baseline mismatch")
    comparisons = {
        arm: speech._paired(outcomes["matched"], events, weights)
        for arm, events in outcomes.items() if arm != "matched"
    }
    checks = speech.screen({"contrast": unique["span"]}, {
        "decision": comparisons["decision"], "ce": comparisons["p63_ce"],
    })
    for k in speech.PAIRS:
        paired = comparisons["p63_contrast"]["paired"][k]
        checks["no_loss_vs_contrast_" + k] = paired["gain"] >= paired["loss"]
    facts = tuple(speech.corpus.saved_fact(row.messages) for row in examples)
    rule = np.array([row.history != speech.corpus.NO_RULE for row in examples])
    strata = {"rule": np.flatnonzero(rule), "no_rule": np.flatnonzero(~rule)}
    return {
        "arms": reports, "unique": unique, "matched_minus": comparisons,
        "selector": selection_audit(rows, facts, outputs, strata),
        "checks": checks, "passed": all(checks.values()),
    }


def evaluate(priors, forecasts, previous, codec):
    old = committed(base.store.local(base.store.SCORE))
    if old["promotion"] is not False or base.evaluate(priors, previous, codec) != old["result"]:
        raise ValueError("P63 replay failed")
    reference = old["result"]
    p43, train46, examples = base.teacher.training()
    inventory = [
        base._vocab([row.prior for row in labels], [row.fact for row in labels]) for labels in (p43, train46)
    ]
    training = {key: inventory[0][key] | inventory[1][key] for key in inventory[0]}
    outputs = {k: combine(forecasts[k], previous[k]) for k in priors}
    text = text_panel(priors["p46"], outputs["p46"], training, examples, codec, reference["p46"])
    seal = committed(speech.reader.PRED)
    _, decisions = speech.reader._read_predictions(seal, seal["source"])
    decision_grades = committed(delivery.factor.SCORE)["panels"]
    inputs = {name: speech.corpus.panel(name) for name in ("p45", "novel")}
    vocabulary = {
        speech.judge.parts(speech.corpus.saved_fact(row.messages))[0]
        for panel in inputs.values() for row in panel
    }
    weights = speech.grade._bootstrap()
    panels = {}
    for name, rows in inputs.items():
        base.check_order(name, tuple(row.messages for row in rows), priors[name], codec)
        panels[name] = speech_panel(
            name, priors[name], rows, outputs[name], codec, vocabulary, training, examples,
            decisions[name], decision_grades[name]["arms"], weights, reference["p49"][name],
        )
    return {
        "p63_replayed": True, "p46": text, "p49": panels,
        "overlap": reference["overlap"], "order_verified": reference["order_verified"],
        "positive_diagnostic": text["passed"] and all(report["passed"] for report in panels.values()),
        "promotion": False,
    }
