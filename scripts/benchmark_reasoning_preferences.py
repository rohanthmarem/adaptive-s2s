from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter_ns

from benchmark_reasoning import ROOT, describe_us, digest
from reasoning_dialogue_sources import (
    MODES,
    PROTOCOL,
    SPEC,
    collect,
    interval,
    normalized,
    schema,
)

from inkling_duplex.reasoning_preferences import (
    Facet,
    PreferenceForm,
    _tokens,
    plan_preferences,
)
from inkling_duplex.reasoning_suggestions import (
    check_preference,
    preference_suggestions,
)

TRACK = tuple(SPEC["preference"]["tracked"])
CURRENT, FIRST, LAST, FOCUSED, COLD, REPAIR = (
    "current",
    "first",
    "last",
    "last_and_any",
    "typed_no_focus",
    "typed",
)
SHADOW = "hypothetical_with_unconfirmed"
ARMS = (CURRENT, FIRST, LAST, FOCUSED, COLD, REPAIR, SHADOW)


def build(options):
    return PreferenceForm(
        (
            Facet(
                "cuisine",
                tuple(options["food"]),
                ("food", "type of food", "kind of food", "type food", "food type", "type", "kind"),
                (
                    ("steak house", "steakhouse"),
                    ("barbecue", "barbeque"),
                    ("sea food", "seafood"),
                    ("gastro pub", "gastropub"),
                ),
                links=("serves", "serving", "serve"),
            ),
            Facet(
                "price range",
                tuple(options["pricerange"]),
                ("price", "cost", "budget"),
                (
                    ("moderately priced", "moderate"),
                    ("moderate priced", "moderate"),
                    ("moderately", "moderate"),
                    ("cheaply priced", "cheap"),
                    ("expensively priced", "expensive"),
                ),
            ),
            Facet(
                "area",
                tuple(options["area"]),
                (
                    "part of town",
                    "part of the town",
                    "side of town",
                    "side of the town",
                    "of town",
                    "of the town",
                    "part",
                ),
                (("center", "centre"),),
            ),
        ),
        ("restaurant", "restaurants", "place", "one", "somewhere"),
    )


def target(turn):
    return tuple("" if turn.goal.get(k) == "dontcare" else turn.goal.get(k) for k in TRACK)


def literal_updates(form, text, focus):
    values = {}
    words = _tokens(text)
    if focus is not None and " ".join(words) in (
        "i dont care",
        "dont care",
        "i do not care",
        "doesn't matter",
        "doesnt matter",
        "it doesnt matter",
        "any",
        "anything",
        "no preference",
    ):
        return {focus: ""}
    while words:
        n, found = form._match(words)
        if len(found) == 1:
            kind, i, v = next(iter(found))
            if kind == "value":
                values[i] = v
        words = words[n or 1 :]
    return values


def predict(arm, form, prompt, text, alts, prior):
    focus = form.question_focus(prompt) if arm in (FOCUSED, REPAIR, SHADOW) else None
    if arm == SHADOW:
        confirmed, hypothetical = prior or (None, (None,) * len(TRACK))
        p = plan_preferences(
            text, form=form, state=confirmed, focus=focus, use_pending=False, alternatives=alts
        )
        proposals = (
            ()
            if p
            else preference_suggestions(text, form=form, state=confirmed, focus=focus, alternatives=alts)
        )
        estimate = list(hypothetical)
        if p:
            confirmed = p.state
            for i, v in p.evidence:
                estimate[i] = v
        else:
            for candidate in proposals:
                estimate[candidate.field] = candidate.value
        return (confirmed, tuple(estimate)), tuple(estimate), proposals
    if arm in (COLD, REPAIR):
        p = plan_preferences(text, form=form, state=prior, focus=focus, use_pending=False, alternatives=alts)
        state = p.state if p else prior
        values = state.values if state else (None,) * len(TRACK)
        return state, values, p
    changes = literal_updates(form, text, focus)
    if any(literal_updates(form, other, focus) != changes for other in alts):
        changes = {}
    values = [None] * len(TRACK) if arm == CURRENT or prior is None else list(prior)
    for i, v in changes.items():
        if arm != FIRST or values[i] is None:
            values[i] = v
    return tuple(values), tuple(values), None


def selection(old, truth):
    return tuple(
        i
        for i, (v, w) in enumerate(zip(old, truth, strict=True))
        if v != w and v is not None and w is not None
    )


def stats(values, last, old, truth, replaced):
    kept = [i for i in range(len(TRACK)) if old[i] == truth[i] and truth[i] is not None]
    return {
        "n": 1,
        "joint": int(values == truth),
        "replacements": len(replaced),
        "replacement_correct": sum(values[i] == truth[i] for i in replaced),
        "unchanged_known": len(kept),
        "unchanged_correct": sum(values[i] == truth[i] for i in kept),
        "previously_correct_lost": sum(last[i] == truth[i] and values[i] != truth[i] for i in kept),
    }


def evidence(plan, truth, old, turn):
    if not plan:
        return Counter(defer=1)
    out = Counter({plan.action: 1})
    if plan.evidence:
        right = all(truth[i] == v for i, v in plan.evidence)
        out.update(
            updates=1, update_exact=right, without_goal_change=old == truth, with_request=bool(turn.requested)
        )
        if plan.direct_reply:
            out.update(
                acknowledged_exact=right,
                acknowledged_with_request=bool(turn.requested),
                acknowledged_without_change=old == truth,
            )
    return out


def summary(calls):
    total = Counter()
    for c in calls:
        total.update(c)
    return {
        **total,
        "clusters": len(calls),
        "delta_pp_95": interval([(c["n"], c["gain"] - c["loss"]) for c in calls]),
    }


def sources():
    paths = [
        Path(__file__),
        Path(__file__).with_name("reasoning_dialogue_sources.py"),
        ROOT / "src/inkling_duplex/reasoning_preferences.py",
        ROOT / "src/inkling_duplex/reasoning_suggestions.py",
        ROOT / "experiments/reasoning/dialogue_transfer_protocol.json",
    ]
    return {p.name: digest(p) for p in paths}


def run(phase):
    options = schema(2)["ontology"]["informable"]
    then = perf_counter_ns()
    form = build(options)
    build_us = (perf_counter_ns() - then) / 1000
    exposed = {normalized(t.manual) for d in collect("dstc2_dev") for t in d} if phase == "test" else set()
    result = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    behavior = defaultdict(lambda: defaultdict(Counter))
    times = defaultdict(lambda: defaultdict(list))
    differences = defaultdict(lambda: defaultdict(list))
    base = Counter()
    types = Counter()
    unique = set()
    order = list(ARMS)
    rng = random.Random(71904)
    for dialog in collect("dstc2_test" if phase == "test" else "dstc2_dev"):
        base["dialogs"] += 1
        changed = False
        local = defaultdict(lambda: defaultdict(Counter))
        old = (None,) * len(TRACK)
        active = defaultdict(dict)
        prior_values = defaultdict(dict)
        for turn in dialog:
            truth = target(turn)
            replaced = selection(old, truth)
            groups = ["all"]
            if replaced:
                changed = True
                groups.append("replacement")
                types.update(TRACK[i] for i in replaced)
                if normalized(turn.manual) not in exposed:
                    groups.append("unseen_replacement")
                    if normalized(turn.manual) not in unique:
                        groups.append("first_unseen_replacement")
                        unique.add(normalized(turn.manual))
            elif truth == old:
                groups.append("unchanged")
            else:
                groups.append("other_update")
            base.update(
                turns=1,
                replacements=bool(replaced),
                at_least_one_asr=bool(turn.live),
                three_asr=len(turn.live) == 3,
            )
            for mode in MODES:
                text, alts = turn.hypotheses(mode)
                before = active[mode].get(REPAIR)
                rng.shuffle(order)
                predictions = {}
                for arm in order:
                    then = perf_counter_ns()
                    new, values, p = predict(arm, form, turn.prompt, text, alts, active[mode].get(arm))
                    times[mode][arm].append(perf_counter_ns() - then)
                    active[mode][arm] = new
                    predictions[arm] = values
                    counts = stats(
                        values, prior_values[mode].get(arm, (None,) * len(TRACK)), old, truth, replaced
                    )
                    prior_values[mode][arm] = values
                    for group in groups:
                        result[mode][group][arm].update(counts)
                    if arm in (REPAIR, COLD):
                        behavior[mode][arm].update(evidence(p, truth, old, turn))
                    if arm == SHADOW and p:
                        behavior[mode][arm].update(
                            turns=1,
                            proposed=len(p),
                            proposed_exact=sum(truth[v.field] == v.value for v in p),
                            new_correct=sum(truth[v.field] == v.value and old[v.field] != v.value for v in p),
                            with_request=bool(turn.requested),
                        )
                    if arm == REPAIR:
                        start = perf_counter_ns()
                        check = check_preference(
                            text,
                            form=form,
                            state=before,
                            focus=form.question_focus(turn.prompt),
                            alternatives=alts,
                            verify_explicit=True,
                        )
                        times[mode]["verify_or_clarify"].append(perf_counter_ns() - start)
                        if check:
                            candidate = check.suggestion
                            approved = check.reply("yes", form=form, state=before)
                            denied = check.reply("no", form=form, state=before)
                            ambiguous = check.reply("yes", form=form, state=before, alternatives=["no"])
                            behavior[mode]["verify_or_clarify"].update(
                                checks=1,
                                unconfirmed_only=not p,
                                check_exact=truth[candidate.field] == candidate.value,
                                check_with_request=bool(turn.requested),
                                synthetic_yes_writes_exact_field=bool(
                                    approved and approved.evidence == ((candidate.field, candidate.value),)
                                ),
                                synthetic_no_no_write=bool(denied and not denied.evidence),
                                synthetic_conflict_no_write=ambiguous is None,
                            )
                if replaced:
                    right = predictions[REPAIR] == truth
                    for arm in (LAST, FOCUSED, COLD):
                        other = predictions[arm] == truth
                        local[mode][arm].update(n=1, gain=right and not other, loss=other and not right)
                    other = predictions[FOCUSED] == truth
                    diagnostic = predictions[SHADOW] == truth
                    local[mode]["diagnostic"].update(
                        n=1, gain=diagnostic and not other, loss=other and not diagnostic
                    )
            old = truth
        base["dialogs_with_replacements"] += changed
        for mode, arms in local.items():
            for arm, c in arms.items():
                differences[mode][arm].append(c)
    return {
        "phase": phase,
        "source": sources(),
        "protocol": digest(PROTOCOL),
        "summary": base,
        "fields_changed": types,
        "counts": result,
        "responses": behavior,
        "timings_us": {m: {a: describe_us(times) for a, times in arms.items()} for m, arms in times.items()},
        "form_us": round(build_us, 3),
        "paired_typed_replacement_vs": {
            m: {a: summary(v) for a, v in arms.items() if a != "diagnostic"}
            for m, arms in differences.items()
        },
        "paired_hypothetical_vs_focused": {m: summary(arms["diagnostic"]) for m, arms in differences.items()},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("development", "test"), required=True)
    p.add_argument("--fetch", action="store_true", required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    r = run(args.phase)
    if args.output:
        args.output.write_text(json.dumps(r, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(r["summary"])
    for mode, groups in r["counts"].items():
        print(
            mode,
            {
                arm: (
                    groups["all"][arm]["joint"],
                    groups["replacement"][arm]["joint"],
                    groups["replacement"][arm]["replacement_correct"],
                )
                for arm in ARMS
            },
        )
        print(r["responses"][mode][REPAIR], r["timings_us"][mode][REPAIR])


if __name__ == "__main__":
    main()
