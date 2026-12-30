from __future__ import annotations

import itertools
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from scripts import v6_copy_reply as model
from scripts import v6_copy_reply_capture as capture
from scripts import v6_copy_reply_store as store
from scripts import v6_copy_reply_training as teacher
from scripts import v6_free_reply_data as data
from scripts import v6_free_reply_judge as judge
from scripts import v6_free_reply_score as p46
from scripts.v6_rav_ratings_data import committed


def _normalize(s):
    return " ".join(s.casefold().split())


def _topic(fact):
    return _normalize(re.sub(r"\d+", "", fact))


def _vocab(priors, facts):
    return {
        "priors": set(priors), "facts": {_normalize(s) for s in facts if s},
        "topics": {_topic(s) for s in facts if s},
        "identifiers": {n for s in facts if s for n in re.findall(r"\d+", s)},
        "prior_numbers": {n for s in priors for n in re.findall(r"\d+", s)},
    }


def _contains(text, phrase):
    return bool(phrase and re.search(r"(?<!\w)" + re.escape(_normalize(phrase)) + r"(?!\w)", _normalize(text)))


def overlaps(groups):
    def counts(a, b):
        return {field: len(a[field] & b[field]) for field in a}

    return {
        "distinct": {k: counts(v, v) for k, v in groups.items()},
        "intersection": {a + "__" + b: counts(groups[a], groups[b]) for a, b in itertools.combinations(groups, 2)},
    }


def disjoint(facts, training):
    return {
        "topic": np.asarray([bool(s) and _topic(s) not in training["topics"] for s in facts]),
        "fact": np.asarray([bool(s) and _normalize(s) not in training["facts"] for s in facts]),
        "number": np.asarray([bool(s) and set(re.findall(r"\d+", s)).isdisjoint(training["prior_numbers"]) for s in facts]),
        "topic_substring": np.asarray([
            bool(s) and not any(_contains(t, _topic(s)) for t in training["topics"]) for s in facts
        ]),
    }


def _form(text, fact):
    value = _normalize(text)
    if fact:
        value = re.sub(r"(?<!\w)" + re.escape(_normalize(fact)) + r"(?!\w)", "<fact>", value)
    return re.sub(r"\d+", "<num>", value)


def reuse(texts, facts, examples):
    train_exact = {_normalize(text) for row in examples for text in row.targets}
    train_shapes = {_form(text, row.label.fact) for row in examples for text in row.targets}
    counts = Counter(_form(text, fact) for text, fact in zip(texts, facts, strict=True))
    return {
        "n": len(texts), "distinct_raw": len(set(texts)), "distinct_delexicalized": len(counts),
        "largest_delexicalized_count": max(counts.values()),
        "training_raw": sum(_normalize(text) in train_exact for text in texts),
        "training_delexicalized": sum(n for form, n in counts.items() if form in train_shapes),
    }


def budget(reply, codec):
    ids = codec.encode(reply.text, add_special_tokens=False).ids
    special = any(t < 0 or t >= min(judge.STOPS) for t in ids)
    readable = codec.decode(ids, skip_special_tokens=False) == reply.text
    tokens = len(ids) + int(reply.stopped)
    trigrams = list(zip(ids, ids[1:], ids[2:]))
    return {
        "special": special or not readable,
        "empty": not reply.text.strip(), "stopped": reply.stopped,
        "capped": not reply.stopped or tokens > judge.CAP, "tokens": tokens,
        "trigrams": len(trigrams), "repeated_trigrams": len(trigrams) - len(set(trigrams)),
    }


def _evidence(reply, prior, fact):
    words = model.tokens((prior,))
    expected = teacher.align(words, fact)
    copied = tuple(i for i in reply.sources if i >= 0)
    return {
        "selected": bool(reply.selected), "copied": bool(copied),
        "evidence_exact": reply.selected == expected, "copy_exact": copied == expected,
        "incomplete_copy": reply.selected != copied, "copy_words": len(copied),
        "selected_words": len(reply.selected),
    }


def _literal(text, topic, number, fact):
    numbers = re.findall(r"\d+", text)
    return {
        "literal_topic": _contains(text, topic), "literal_fact": _contains(text, fact),
        "literal_identifier": number is not None and numbers == [number],
        "missing_identifier": number is not None and not numbers,
        "wrong_number": bool(numbers) and number not in numbers,
        "extra_number": len(numbers) > 1,
    }


def _row(reply, prior, key, codec):
    result = judge.judge(reply.text, key)
    info = budget(reply, codec)
    flags = {
        "strict": result["correct"] and not (info["capped"] or info["special"] or info["empty"]),
        "overclarify": key.permission is not None and result["clarify"],
        "other_number": result["number"] is not None and result["number"] not in key.numbers,
        "wrong_topic": result["topic"] is not None and result["topic"] != key.topic,
    }
    return {
        **{k: result[k] for k in ("action", "fact", "correct", "direct", "permission", "clarify", "unknown", "distractor", "hallucination")},
        **flags, **info, **_literal(reply.text, key.topic, key.number, key.fact),
        **_evidence(reply, prior, key.fact),
    }


def _columns(records):
    return {k: np.asarray([row[k] for row in records]) for k in records[0]}


def _totals(values, ix):
    return {"rows": int(ix.size), **{k: int(v[ix].sum()) for k, v in values.items() if k != "act"}}


def _tally(flags):
    return {"rows": int(flags.size), "hits": int(flags.sum())}


def check_order(name, prompts, priors, codec):
    from scripts.v6_free_reply_inputs import fallback
    from scripts.v6_reversal_inputs import render

    ids = store.prompt_packet(name, ("ids",))["ids"]
    if ids.shape != (len(prompts), capture.WIDTH) or ids.dtype != np.int64:
        raise ValueError("Changed order audit table")
    for row, prompt, prior in zip(ids, prompts, priors, strict=True):
        actual = fallback(prompt) if name in ("p46", "train") else prompt
        expected = codec.encode(render(actual), add_special_tokens=False).ids
        if prior != prompt[1][1] or row[:len(expected)].tolist() != expected or (row[len(expected):] != -1).any():
            raise ValueError("Changed prompt, order or prior")


def _train_order(examples, codec):
    from scripts.v6_free_reply_inputs import pack_targets

    prompts = tuple(row.messages for row in data.train())
    check_order("train", prompts, tuple(row.label.prior for row in examples), codec)
    expected = pack_targets(tuple(row.targets for row in examples), codec)
    if not np.array_equal(store.prompt_packet("train", ("targets",))["targets"], expected):
        raise ValueError("Changed P46 training replies or order")


def _pairs(correct, groups):
    cube = correct[groups["cross_saved"]].reshape(-1, 2, 2, 2)
    return {
        "cue": _tally(cube.all(3)), "rule": _tally(cube.all(2)),
        "selection": _tally(cube.all(1)), "cue_and_rule": _tally(cube.all((2, 3))),
        "override": _tally(correct[groups["override"]].all(1)),
        "no_cue": _tally(correct[groups["no_cue"]].all(1)),
    }


def _tally_arm(values, groups, masks):
    return {
        "groups": {k: _totals(values, ix) for k, ix in groups.items()},
        "strict_pairs": _pairs(values["strict"], groups),
        "strict_disjoint_train": {k: _tally(values["strict"][mask]) for k, mask in masks.items()},
    }


def _baseline(keys, groups, codec):
    raw = store.p46_packets("attention", "direct", "permission")
    ask = store.means(raw["attention"], len(keys)) > 0
    for name in ("direct", "permission"):
        p46._validate_paths(raw[name])
    paths = np.where(ask[:, None], raw["permission"], raw["direct"])

    def decode(body):
        return codec.decode(body, skip_special_tokens=False)

    base = p46._observations(paths, decode, keys)
    report, _ = p46._arm(base, groups)
    expected = committed(store.PLAN.with_name("free_reply_validation.json"))
    if report != expected["result"]["arms"]["attention"]:
        raise ValueError("P46 attention realization parity failed")
    texts = [
        "" if base["special"][i] else decode(row[:int(base["tokens"][i]) - int(base["stopped"][i])].tolist())
        for i, row in enumerate(paths)
    ]
    literals = _columns([_literal(t, k.topic, k.number, k.fact) for t, k in zip(texts, keys, strict=True)])
    return ask, texts, {**base, **literals, "capped": ~base["stopped"]}


def _d38(prompts, keys, groups, values, codec):
    from scripts import v6_fact_pointer_report as d36
    from scripts import v6_step_pointer_inputs as d38

    folder = Path("experiments/decode/step_pointer")
    proof = committed(folder / "predictions.json")
    result = committed(folder / "result.json")
    file = Path("out/decode/step_pointer/runs") / proof["job"] / "measurements.npz"
    table = store.fields(file, proof["run"]["outputs"][file.name], ("seen_paths", "extra_paths"))
    strata = {}
    for name, indices in d38.selection(prompts).items():
        paths = table[name + "_paths"]
        if paths.shape != (4, 64, judge.CAP) or paths.dtype != np.int64:
            raise ValueError("Expected the four D38 interventions")
        layout = d36.subset(groups, indices)
        base = d36.observations(paths[1], lambda v: codec.decode(v, skip_special_tokens=False), [keys[i] for i in indices])
        old = d36.arm(base, layout)
        if old != result["strata"][name]["arms"]["pointer"]:
            raise ValueError("D38 graded parity failed")
        current = {k: v[indices] for k, v in values.items()}
        strata[name] = {
            "d38": {k: summary["strict"] for k, summary in old.items()},
            "contrast": {k: int(current["strict"][ix].sum()) for k, ix in layout.items()},
            "paired": d36.paired(base, current, layout),
        }
    return strata


def _screen(arms, deltas):
    current, ce, old = (arms[k]["groups"] for k in ("contrast", "ce", "p46"))
    return {
        "beats_p46_saved_lower95": deltas["p46"]["rows"]["low"] > 0,
        "beats_ce_after_dropping_any_topic": deltas["ce"]["min_net_after_drop"] > 0,
        "neither_nondecreasing": current["neither"]["strict"] >= max(ce["neither"]["strict"], old["neither"]["strict"]),
        "no_neither_hallucination": current["neither"]["hallucination"] == 0,
        "no_increase_saved_distractor": current["saved"]["distractor"] <= ce["saved"]["distractor"],
    }


def paired(a, b, draws):
    counts = a.sum(1) - b.sum(1)
    return {
        **p46._compare(a, b, draws),
        "gains": int((a & ~b).sum()), "losses": int((b & ~a).sum()),
        "min_net_after_drop": int(counts.sum() - counts.max()),
    }


def _candidates(outputs, ask, arm):
    if arm == "no_action":
        return outputs[arm, 0]
    if arm == "invert_action":
        arm, ask = "contrast", ~ask
    return tuple(outputs[arm, 1 if permission else -1][i] for i, permission in enumerate(ask))


def _swap_checks(outputs):
    pairs = [(a, b) for s in (-1, 1) for a, b in zip(outputs["contrast", s], outputs["swap", s], strict=True)]
    invariant = sum(
        (a.selected, a.operations, a.sources) == (b.selected, b.operations, b.sources) for a, b in pairs
    )
    if invariant != len(pairs):
        raise ValueError("Changing numeric identity changed masked features or decoder state")
    return {"both_sign_traces_unchanged": invariant, "reply_changed": sum(a.text != b.text for a, b in pairs)}


def _p46(priors, outputs, training, examples, codec):
    prompts, keys = data.blind(), data.dev_key()
    check_order("p46", prompts, priors, codec)
    groups = p46._layout(prompts, keys)
    ask, historical, base = _baseline(keys, groups, codec)
    facts = tuple(k.fact for k in keys)
    masks = disjoint(facts, training)
    values = {"p46": base}
    arms = {"p46": _tally_arm(base, groups, masks) | {"surface": reuse(historical, facts, examples)}}
    for name in ("contrast", "ce", "no_copy", "no_action", "invert_action", "swap"):
        replies = _candidates(outputs, ask, name)
        visible, labels = priors, keys
        if name == "swap":
            visible = tuple(capture.swap(t) for t in priors)
            labels = tuple(replace(k, numbers=k.numbers[::-1]) for k in keys)
        actual = tuple(k.fact for k in labels)
        rows = [_row(r, t, k, codec) for r, t, k in zip(replies, visible, labels, strict=True)]
        values[name] = _columns(rows)
        arms[name] = _tally_arm(values[name], groups, disjoint(actual, training) if name == "swap" else masks)
        arms[name]["surface"] = reuse([r.text for r in replies], actual, examples)
    saved = groups["saved"]
    draws = np.random.Generator(np.random.PCG64(296461)).integers(0, 32, (10000, 32))
    current = values["contrast"]["strict"][saved]
    comparisons = {
        k: paired(current, v["strict"][saved], draws) for k, v in values.items() if k != "contrast"
    }
    reader = np.array([k.permission is True for k in keys]) == ask
    checks = _screen(arms, comparisons)
    return {
        "arms": arms, "saved_contrast_minus": comparisons,
        "reader_correct_saved": _tally(reader[saved]),
        "saved_joint_strict_with_swapped_values": _tally(current & values["swap"]["strict"][saved]),
        "swap_audit": _swap_checks(outputs),
        "d38": _d38(prompts, keys, groups, values["contrast"], codec),
        "checks": checks, "passed": all(checks.values()),
    }, facts


def evaluate(priors, forecasts, codec):
    from scripts import v6_copy_reply_speech as speech

    p43, train46, examples = teacher.training()
    _train_order(examples, codec)
    inventory = {
        name: _vocab([r.prior for r in labels], [r.fact for r in labels])
        for name, labels in (("p43_train", p43), ("p46_train", train46))
    }
    training = {k: inventory["p43_train"][k] | inventory["p46_train"][k] for k in inventory["p43_train"]}
    text, facts = _p46(priors["p46"], forecasts["p46"], training, examples, codec)
    inventory["p46_dev"] = _vocab(priors["p46"], facts)
    panels, speech_facts = speech.evaluate(priors, forecasts, training, examples, codec)
    for name, values in speech_facts.items():
        inventory[name] = _vocab(priors[name], values)
    return {
        "p46": text, "p49": panels, "overlap": overlaps(inventory),
        "order_verified": ["p46_train_references", "p46_train", "p46_dev", "p45", "novel"],
        "positive_diagnostic": text["passed"] and all(v["passed"] for v in panels.values()),
        "promotion": False,
    }
