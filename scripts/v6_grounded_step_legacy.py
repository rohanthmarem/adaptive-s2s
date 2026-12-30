from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts import v6_copy_reply_score as previous
from scripts import v6_copy_reply_store as store
from scripts import v6_grounded_step as step
from scripts import v6_grounded_step_capture as capture
from scripts import v6_grounded_step_references as references
from scripts import v6_grounded_step_score as score
from scripts import v6_grounding_transfer_grade as rubric
from scripts.v6_rav_ratings_data import committed


FACT = (*step.SYSTEMS, *capture.BASE_FACT)
RULE = (*step.SYSTEMS, *capture.BASE_RULE)
SAVED = Path("experiments/encoder_v6/evidence_gate_score.json")


def difference(a, b):
    if a.dtype != bool or b.dtype != bool or a.shape != b.shape:
        raise ValueError("Unpaired diagnostic observations")
    return {"n": int(a.size), "wins": int((a & ~b).sum()), "losses": int((b & ~a).sum())}


def replies(name, packet, model, baseline, decoder, guard):
    capture.check_alignment(model, baseline)
    for i, item in enumerate(packet.items):
        if i % 32 == 0:
            guard()
        result = capture.replay_row(decoder, item, i, name, model, False)
        result.update(capture.replay_row(decoder, item, i, name, baseline, True))
        if tuple(result) != FACT:
            raise ValueError("Incomplete legacy reader controls")
        yield item.history, result


def p82(packet, model, baseline, decoder, codec, guard):
    from scripts import v6_grounding_transfer_run as run

    bank = run._author()
    seal = committed(run.INPUT)
    if (
        any(seal[k] != v for k, v in bank.binding().items())
        or bank.public() != store.local(run.PUBLIC).read_bytes()
        or bank.private() != store.local(run.KEY).read_bytes()
        or tuple(x.history for x in packet.items) != bank.priors
    ):
        raise ValueError("Previous P82 labels or history order changed")
    judge = rubric.Judge(bank.lexicon, codec)
    signed = {arm: rubric._events() for arm in FACT}
    for key, (text, by_arm) in zip(bank.keys, replies("p82", packet, model, baseline, decoder, guard), strict=True):
        for j, sign in enumerate(step.SIGNS[:2]):
            cached = {}
            answer = key.expected(sign)
            for arm, options in by_arm.items():
                reply = options[sign]
                signature = (reply.text, reply.stopped, reply.selected, reply.sources)
                if signature not in cached:
                    cached[signature] = judge.row(reply, text, answer)
                for field, value in cached[signature].items():
                    signed[arm][field][(*key.address, j)] = value
    fields = {arm: rubric.measures(v) for arm, v in signed.items()}
    stats = {arm: {name: rubric.count(v) for name, v in group.items()} for arm, group in fields.items()}
    expected = committed(run.SCORE)["result"]["endpoints"]
    for arm, historical in zip(capture.BASE_FACT, run.panel.ARMS, strict=True):
        if stats[arm] != expected[historical]:
            raise ValueError("P82 signed, abstention or twin replay drift")
    samples = rubric.weights()
    paired = {}
    for arm in FACT[1:]:
        guard()
        paired[arm] = {
            k: rubric.paired(fields["shared"][k], fields[arm][k], samples)
            for k in (
                "full_strict", "strict_factual", "strict_neither", "neither_hallucination",
                "neither_detail", "factual_copy", "factual_literal", "factual_unextended",
            )
        }
    return {
        "endpoints": stats, "shared_minus": paired,
        "strict_losses_vs_P77": sum(paired["P77"][k]["losses"] for k in ("strict_factual", "strict_neither")),
        "full_twin_losses_vs_P77": paired["P77"]["full_strict"]["losses"],
    }


def p46(packet, model, baseline, decoder, codec, guard):
    priors = tuple(x.history for x in packet.items)
    prompts, keys = previous.data.blind(), previous.data.dev_key()
    previous.check_order("p46", prompts, priors, codec)
    groups = previous.p46._layout(prompts, keys)
    ask, _, _ = previous._baseline(keys, groups, codec)
    rows = {name: [] for name in FACT}
    output = replies("p46", packet, model, baseline, decoder, guard)
    for key, choice, (text, by_arm) in zip(keys, ask, output, strict=True):
        for arm, options in by_arm.items():
            rows[arm].append(previous._row(options[1 if choice else -1], text, key, codec))
    values = {k: previous._columns(v) for k, v in rows.items()}
    stats = {
        arm: {group: previous._totals(columns, groups[group]) for group in ("saved", "neither")}
        for arm, columns in values.items()
    }
    expected = committed(SAVED)["result"]["p77"]["p46"]["arms"]["span"]["groups"]
    if any(
        stats["P77"][k][name] != expected[k][name]
        for k in ("saved", "neither") for name in ("strict", "hallucination", "evidence_exact", "copy_exact")
    ):
        raise ValueError("Changed P46 reader or copy controls")
    rng = np.random.Generator(np.random.PCG64(296461))
    samples = rng.integers(0, 32, (10000, 32))
    paired = {
        arm: {
            group: previous.paired(values["shared"]["strict"][groups[group]], values[arm]["strict"][groups[group]], samples)
            for group in ("saved", "neither")
        } for arm in FACT[1:]
    }
    return {
        "arms": stats, "shared_minus": paired,
        "strict_losses_vs_P77": sum(v["losses"] for v in paired["P77"].values()),
    }


def support(choices, gold, targets, pairs, expected):
    left, right = pairs.T
    identified = gold >= 0
    active = (targets != 0).all(axis=1)
    observed = identified & active
    two = observed[left] & observed[right] & (gold[left] != gold[right])
    n = int(observed.sum())
    reference = expected["selection"]["strata"]["scored"]["selectors"]
    correct = {}
    for name, (choices_, edges) in choices.items():
        if name == "no_request" and not np.array_equal(choices_[left], choices_[right]):
            raise ValueError("Request-free model changed choices on the same history")
        hit = choices_ == gold
        correct[name] = {
            "support": hit[observed],
            "both_endpoints": (np.sign(edges) == targets).all(axis=1)[active],
            "different_history_pair": (hit[left] & hit[right])[two],
            "no_rule_abstention": (choices_ < 0)[~active],
            "query_answered": (choices_ >= 0)[active],
        }
    summary = {k: {label: rubric.count(flags) for label, flags in v.items()} for k, v in correct.items()}
    for k, previous_arm in zip(capture.BASE_RULE, references.REFERENCE_RULES, strict=True):
        if (
            summary[k]["support"]["hits"] != reference[previous_arm]["correct_support"]
            or summary[k]["both_endpoints"]["hits"] != reference[previous_arm]["both_endpoints"]
        ):
            raise ValueError("Frozen support or action endpoint drift")
    deltas = {
        k: {label: difference(correct["shared"][label], flags) for label, flags in v.items()}
        for k, v in correct.items() if k != "shared"
    }
    return {
        "rows": len(gold), "scored": int(active.sum()), "identified": n,
        "unidentified_scored": int(active.sum()) - n, "arms": summary, "shared_minus": deltas,
    }


def p59(packet, choices, original, expected, guard):
    from scripts import v6_fresh_requests_metrics as metrics
    from scripts import v6_scope_choice_score as prior
    from scripts import v6_update_transfer as transfer

    audit, _, align = original
    keys = transfer.panel.key()
    gold, signs, _, pairs = prior._transfer_labels(audit, align, packet.original, keys)
    readout = support(choices, gold, signs, pairs, expected)
    fields = ("scored", "joint8", "exception_joint8", "strict4", "licensed", "fixed", "override")
    counts = committed(transfer.PLAN.with_name("fresh_requests_plan.json"))["metrics"]["n_per_actor"]
    values = {arm: transfer.prior.decide(pair, align["topic"], align["matched"]) for arm, (_, pair) in choices.items()}
    guard()
    groups, rates = transfer.evaluate(values, fields, counts)
    for arm, original_arm in zip(capture.BASE_RULE, references.REFERENCE_RULES, strict=True):
        if any(
            record["arms"][arm] != expected["groups"][group]["arms"][original_arm]
            for group, record in groups.items()
        ):
            raise ValueError("P59 transfer parity failed")
    eligible = pairs[(signs[pairs[:, 0]] != 0).all(1)]
    heads = [keys[j] for j in eligible[:, 0]]
    lo, hi = metrics._pairs(heads, "live_neutral", -1, 1)
    joints, summary = {}, {}
    for arm, values_ in values.items():
        correct = (np.sign(values_[:, :, eligible, :]) == signs[eligible]).all(axis=(-2, -1))
        joints[arm] = correct[:, :, lo] & correct[:, :, hi]
        if rubric.count(joints[arm]) != groups["all"]["arms"][arm]["metrics"]["joint8"]:
            raise ValueError("Joint8 matched decisions disagree with P59")
    for group, record in groups.items():
        summary[group] = {
            arm: {k: result["metrics"][k] for k in fields}
            for arm, result in record["arms"].items()
        }
    comparisons = {
        k: difference(joints["shared"], joints[k]) | {"actor_deltas": transfer.compare(rates["shared"], v)}
        for k, v in rates.items() if k != "shared"
    }
    guard()
    return {"selection": readout, "actions": summary, "joint8_shared_minus": comparisons}


def paired_actions(name, choices, original, expected):
    from scripts import v6_update_choice_score as old

    audit, _, align = original
    gold, _, targets = old._labels(name, audit | align)
    signs = np.where(targets >= 0, 2 * targets - 1, 0)
    readout = support(choices, gold, signs, align["prompt"].reshape(-1, 2), expected)
    key, frames = old.grade._key(name)
    weights = old.grade._bootstrap()
    results, events = {}, {}
    fields = ("scored", "strict4", "joint8", "licensed", "fixed", "exception")
    for arm, (_, edges) in choices.items():
        table = old.capture.blend(align, edges, align["available"])
        values, ties = old.grade._play(arm, table, key, frames)
        hit = (values[:1] >= 0) & (values[:1] == key)
        flags = {k: v for k, v in old.grade._groups(hit).items() if k in fields}
        flags.update({k + "_ties_fail": v for k, v in old.grade._groups(hit & ~ties[:1]).items() if k in fields})
        results[arm] = {k: rubric.count(v) for k, v in flags.items()}
        events[arm] = flags
    for arm, original_arm in zip(capture.BASE_RULE, references.REFERENCE_RULES, strict=True):
        for k in (*fields, "strict4_ties_fail", "joint8_ties_fail"):
            if (
                results[arm][k]["hits"] != expected["arms"][original_arm]["hits"][k]
                or results[arm][k]["n"] != expected["denominators"][k]
            ):
                raise ValueError("Legacy paired action mismatch")
    comparisons = {}
    for arm in RULE[1:]:
        primary, other = events["shared"], events[arm]
        x = {
            k: old.grade._counts(primary[k])[0] - old.grade._counts(other[k])[0]
            for k in primary
        }
        totals = {k: events["shared"][k].size for k in primary}
        comparisons[arm] = difference(primary["joint8"], other["joint8"]) | {
            "ties_fail": difference(primary["joint8_ties_fail"], other["joint8_ties_fail"]),
            "actor_deltas": old.grade._intervals(weights, x, totals),
        }
    return {"selection": readout, "actions": results, "joint8_shared_minus": comparisons}


def evaluate(packets, learned, baseline, decoder, codec, guard):
    from scripts import v6_apply_policy_run as old

    guard()
    original, proof = old.verified()
    expected = committed(old.SCORE)
    if any(expected[k] != v for k, v in proof.items()):
        raise ValueError("P79 score lineage changed")
    report = {
        "p82": p82(packets["p82"], learned["p82"], baseline["p82"], decoder, codec, guard),
        "p46": p46(packets["p46"], learned["p46"], baseline["p46"], decoder, codec, guard),
    }
    losses = {
        "p46_vs_P77": report["p46"]["strict_losses_vs_P77"],
        "p82_vs_P77": report["p82"]["strict_losses_vs_P77"],
        "p82_twins_vs_P77": report["p82"]["full_twin_losses_vs_P77"],
    }
    for name in old.prior.PANELS:
        guard()
        references.parity(name, packets[name], baseline[name], original)
        capture.check_alignment(learned[name], baseline[name])
        choices = score.policy_rows(learned[name], baseline[name])
        history = expected["panels"][name]
        result = (
            p59(packets[name], choices, original[name], history, guard) if name == "P59"
            else paired_actions(name, choices, original[name], history)
        )
        report[name] = result
        for arm in ("P79", "P58"):
            losses[name + "_support_vs_" + arm] = result["selection"]["shared_minus"][arm]["support"]["losses"]
            losses[name + "_joint8_vs_" + arm] = result["joint8_shared_minus"][arm]["losses"]
            if name in old.prior.PAIRED:
                losses[name + "_joint8_strict_vs_" + arm] = result["joint8_shared_minus"][arm]["ties_fail"]["losses"]
    guard()
    return {"panels": report, "losses": losses, "any_individual_loss": any(losses.values())}
