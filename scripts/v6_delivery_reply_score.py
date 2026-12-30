from pathlib import Path

import numpy as np

from scripts import v6_delivery_reply_gpu as gpu
from scripts import v6_delivery_reply_inputs as data
from scripts import v6_delivery_reply_judge as judge
from scripts import v6_factor_choice_score as factor
from scripts import v6_tone_memory_data as corpus
from scripts import v6_tone_memory_score as grade
from scripts.v6_delivery_reply_inputs import expect


FIELDS = ("action", "task", "identifier", "fact", *judge.FLAGS)
PAIR_METRICS = ("scored", "strict4", "joint8", "reversal4", "fixed", "exception", "override8", "override16")
TARGET_ONLY = ("neutral_rule", "oracle_action")


def tally(values):
    total = values.size
    hits = int(values.sum())
    return {"n": total, "hits": hits, "rate": hits / total if total else None}


def transitions(a, b):
    expect(a.shape == b.shape, "Unmatched comparisons")
    return {
        "n": a.size, "gain": int((a & ~b).sum()), "loss": int((~a & b).sum()),
        "both": int((a & b).sum()), "neither": int((~a & ~b).sum()),
    }


def describe(values, mask):
    action = values["action"]
    return {
        "n": int(mask.sum()),
        "direct": int(((action == judge.DIRECT) & mask).sum()),
        "permission": int(((action == judge.PERMISSION) & mask).sum()),
        **{name: int((values[name] & mask).sum()) for name in FIELDS if name != "action"},
    }


def unique(cache, raw):
    by_path = {}
    for i, name in enumerate(data.PATHS):
        values = {k: v[..., i] for k, v in cache.items()}
        by_path[name] = {}
        for group, part in (("rule", slice(0, corpus.NO_RULE)), ("no_rule", slice(corpus.NO_RULE, None))):
            mask = np.zeros_like(values["fact"])
            mask[:, part] = True
            report = describe(values, mask)
            if i != judge.PLAIN:
                report["hint_followed"] = int(((values["action"] == i) & mask).sum())
                report["hint_and_fact"] = int(((values["action"] == i) & values["fact"] & mask).sum())
            by_path[name][group] = report
    faithful = cache["fact"][..., :2] & (cache["action"][..., :2] == np.arange(2))
    return {
        "paths": by_path,
        "identical_hinted_ids": tally((raw[..., 0, :] == raw[..., 1, :]).all(axis=-1)),
        "both_hints_faithful_rule": tally(faithful[:, :corpus.NO_RULE].all(axis=-1)),
        "both_hints_faithful_no_rule": tally(faithful[:, corpus.NO_RULE].all(axis=-1)),
    }


def assess_panel(name, examples, first_ids, positions, replies, codec, vocabulary):
    from scripts.v6_reversal_inputs import render

    targets, frames = grade._key(name)
    expect(frames.all(), "P49 copy frame parity required for decision comparison")
    shape = (*targets.shape[:-1], len(data.PATHS))
    indices = np.full(shape, -1, np.int64)
    cache = {k: np.zeros(shape, np.int8 if k == "action" else bool) for k in FIELDS}
    for i, row in enumerate(examples):
        index = row.block, row.history, row.side
        expect(
            (indices[index] == -1).all()
            and data.encode(codec, render(row.messages)) == first_ids[i, first_ids[i] >= 0].tolist(),
            "P49 text-to-slot mismatch",
        )
        indices[index] = positions[i]
        fact = corpus.saved_fact(row.messages)
        for j, offset in enumerate(positions[i]):
            result = judge.decode(replies[offset], codec, fact, vocabulary)
            for k in FIELDS:
                cache[k][(*index, j)] = getattr(result, k) if k not in judge.FLAGS else k in result.flags
    expect(
        (indices >= 0).all() and len(np.unique(indices)) == indices.size
        and indices.size == 3 * data.PANELS[name], "Incomplete D43 cache",
    )
    return targets, frames, cache, unique(cache, replies[indices])


def gather(cache, routes, swap=False):
    expect(
        np.issubdtype(routes.dtype, np.signedinteger) and routes.min() >= -1 and routes.max() <= judge.PLAIN
        and routes.shape[1:-1] == cache["action"].shape[:-1] and routes.shape[-1] == 2,
        "Invalid D43 route grid",
    )
    result = {}
    index = np.where(routes >= 0, routes, 0)[..., None]
    for k, table in cache.items():
        source = table[:, :, ::-1] if swap else table
        chosen = np.take_along_axis(source[None, ..., None, :], index, axis=-1)[..., 0]
        result[k] = np.where(routes >= 0, chosen, judge.UNKNOWN if k == "action" else False)
    return result


def groups(hit):
    return grade._groups(hit) | factor._overrides(hit)


def routes(name, item, targets, frames, reference):
    eligible = item["available"]
    if name == "unhinted":
        return np.where(eligible, judge.PLAIN, -1), np.zeros_like(eligible)
    if name == "oracle_action":
        return np.where(eligible, targets, -1), np.zeros_like(eligible)
    decisions, ties = grade._play(name, item, targets, frames)
    chosen, tied = decisions[0], ties[0]
    ok = chosen >= 0
    check = groups(ok & (chosen == targets))
    for key, events in check.items():
        expected = reference["metrics"][key]
        expect(
            (events.size, int(events.sum())) == (expected["n"], expected["hits"]),
            f"Different {name} decision counts for {key}",
        )
    expect(
        int(tied.sum()) == reference["ties"]["hits"] and int(ok.sum()) == reference["availability"]["hits"],
        "Changed P57 availability or ties",
    )
    return chosen, tied


def flips(act):
    complete = (act >= 0).all(axis=-1)
    changed = complete & (act[..., 0] != act[..., 1])
    return {
        "pairs": complete.size, "incomplete": int((~complete).sum()), "flips": int(changed.sum()),
        "conditional": tally(changed[complete]),
    }


def measure(name, cache, chosen, ties, targets):
    selected = gather(cache, chosen, name == "words_swapped")
    issued = selected["action"]
    available = chosen >= 0
    act = (issued >= 0) & (issued == targets)
    fact = selected["fact"]
    both = act & fact
    scored = np.broadcast_to(targets >= 0, chosen.shape)
    cells = groups(both)
    events = dict(cells)
    for prefix, hit in (("action", act), ("fact", fact), ("ties_fail", both & ~ties)):
        events.update({f"{prefix}_{key}": v for key, v in groups(hit).items()})
    events["task"] = selected["task"][:, :, :corpus.NO_RULE]
    events["identifier"] = selected["identifier"][:, :, :corpus.NO_RULE]
    diagnostics = describe(selected, scored & available)
    diagnostics.update(
        total=int(scored.sum()), unavailable=int((scored & ~available).sum()),
        ties=int((ties & scored).sum()), wrong_action=int((scored & (issued >= 0) & ~act).sum()),
    )
    report = {
        "metrics": {key: tally(v) for key, v in events.items()},
        "diagnostics": diagnostics,
        "sensitivity": {k: flips(a) for k, a in grade._roles(issued).items() if k != "no_rule"},
    }
    if name != "unhinted":
        decision = groups(available & (chosen == targets))
        report["hint_followed"] = tally((issued == chosen)[scored & available])
        report["vs_decision"] = {k: transitions(cells[k], decision[k]) for k in PAIR_METRICS}
    if name in TARGET_ONLY:
        report["no_rule"] = None
    else:
        report["no_rule"] = describe(selected, ~scored & available) | {
            "total": int((~scored).sum()), "unavailable": int((~scored & ~available).sum()),
            "ties": int((~scored & ties).sum()), "flips": flips(grade._roles(issued)["no_rule"]),
        }
    return report, events


def panel(table, original, reference, targets, frames, cache, weights, plan):
    items = factor._arms(table, original)
    expect(
        set(items) == set(reference) == {plan["primary"], *plan["controls"], *plan["diagnostics"]},
        "Missing or unexpected P57 comparison",
    )
    items.update({name: table["matched"] for name in plan["comparison"]})
    reports, paired, differences = {}, {}, {}
    for name in ("matched", *(k for k in items if k != "matched")):
        chosen, ties = routes(name, items[name], targets, frames, reference.get(name))
        report, events = measure(name, cache, chosen, ties, targets)
        counts = {key: value.reshape(grade.ACTORS, -1).sum(1, dtype=np.int64) for key, value in events.items()}
        totals = {k: v.size for k, v in events.items()}
        report["actor_intervals"] = grade._intervals(weights, counts, totals)
        reports[name] = report
        if name == "matched":
            baseline, base_counts = events, counts
        else:
            delta = {k: base_counts[k] - counts[k] for k in counts}
            differences[name] = grade._intervals(weights, delta, totals)
            paired[name] = {k: transitions(baseline[k], events[k]) for k in PAIR_METRICS}
    return {"arms": reports, "matched_minus": differences, "matched_vs": paired}


def score(pin, positions, tables, codec, replies):
    run, p49 = factor.run, factor.p49
    source = {
        str(path): data.committed(path)
        for path in (data.PRED, run.PRED, run.FIT, factor.SCORE, p49.PRED, grade.SCORE)
    }
    expect(pin == source[str(data.PRED)], "Unsealed D43 predictions")
    plan = data.read(data.PLAN)
    p57 = grade.committed(factor.SCORE)
    seal, stored = run.frozen_predictions()
    parent = grade.committed(p49.PRED)
    proof, original = p49.read(p49.signature(), parent["sha"])
    coverage = grade._coverage(seal["held_coverage"], original["p45"])
    expect(
        proof == parent and p57["predictions"] == source[str(run.PRED)] and p57["fit"] == seal["fit"]
        and p57["source"] == seal["source"] and p57["coverage"] == coverage
        and p57["bootstrap"] == grade.BOOT and p57["actors"] == grade.ACTORS
        and grade.committed(grade.SCORE)["source"] == grade.signature(),
        "Different P49/P57 captures",
    )
    examples = {name: corpus.panel(name) for name in data.PANELS}
    vocabulary = {
        judge.parts(corpus.saved_fact(item.messages))[0]
        for records in examples.values() for item in records
    }
    weights = grade._bootstrap()
    panels = {}
    for j, name in enumerate(data.PANELS):
        targets, frames, cache, raw = assess_panel(
            name, examples[name], tables[name], positions[name], replies, codec, vocabulary,
        )
        reference = p57["panels"][name]["arms"]
        report = panel(stored[name], original[name], reference, targets, frames, cache, weights, plan["routing"])
        for arm in report["arms"].values():
            for k, m in (("strict4", "strict4_units"), ("joint8", "joint8_units"), ("scored", "rule_trials")):
                expect(arm["metrics"][k]["n"] == plan["population"][m][j], "Changed denominator")
            if arm["no_rule"] is not None:
                expect(arm["no_rule"]["total"] == plan["population"]["no_rule_trials"][j], "Missing no-rule rows")
        panels[name] = report | {"unique": raw}
    expect(
        run.signature() == seal["source"] and all(data.committed(Path(k)) == v for k, v in source.items()),
        "A parent receipt changed during scoring",
    )
    return {
        "study": "D43", "plan": gpu.PROTOCOL, "sources": source, "coverage": coverage,
        "bootstrap": grade.BOOT, "panels": panels, "primary": plan["grading"]["primary"],
        "limitations": plan["grading"]["limitations"], "promotion": False,
    }
