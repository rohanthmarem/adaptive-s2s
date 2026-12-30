from __future__ import annotations

import time

import numpy as np

from scripts import v6_apply_policy_capture as capture
from scripts import v6_apply_policy_run as run
from scripts import v6_scope_choice_score as prior


def _ratio(a, b):
    return float(a / b) if b else None


def _oracle(audit, gold):
    choices = np.where(gold >= 0, gold, audit["indices"][:, 0])
    return capture.frozen.gather(audit, choices)


def support_report(audit, legacy, gold, targets, strata, pairs, reference):
    capture.aligned(audit, legacy)
    baseline = prior.support_report(legacy, gold, targets, strata, pairs)
    if baseline != reference:
        raise ValueError("Changed P76 support, intervention or role coverage")
    indices = capture.selections(audit, legacy)
    edges = capture.edges(audit, legacy)
    left, right = pairs.T
    if not np.array_equal(indices["no_request"][left], indices["no_request"][right]):
        raise ValueError("P79 request-blind selection depended on the query")
    identified = gold >= 0
    observed = (targets != 0).all(axis=1)
    true = _oracle(audit, gold)
    correct = {arm: (np.sign(endpoint) == targets).all(axis=1) & observed for arm, endpoint in edges.items()}
    exact = {arm: identified & (value == gold) for arm, value in indices.items()}
    primary = exact["matched"]
    old = exact["P68"]
    both = identified[left] & identified[right]
    aligned = primary[left] & primary[right]
    support_ok = (np.sign(true) == targets).all(axis=1)
    response_slot = audit["offsets"][:-1] + np.maximum(gold, 0)
    learned = audit["roles"][response_slot, 4]
    mode = np.where(targets[:, 0] == targets[:, 1], -1, 1)
    roles = {}
    for key, mask in {"scored": observed, **{s: strata == s for s in sorted(set(strata.tolist()))}}.items():
        original = baseline["strata"][key]
        valid = mask & identified
        result = {k: v for k, v in original.items() if k != "selectors"}
        if int((valid & support_ok).sum()) != original["both_on_identified_support"]:
            raise ValueError("P79 oracle endpoint mismatch")
        result["oracle_else_primary_both"] = int((mask & observed & support_ok).sum())
        result["unidentified_both_primary"] = int((mask & ~identified & correct["matched"]).sum())
        result["mode_matches_on_identified"] = int((valid & (np.sign(learned) == mode)).sum())
        result["selectors"] = {}
        for name, choice in indices.items():
            chosen = choice >= 0
            hit = mask & exact[name]
            scope = {
                "selected": int((mask & chosen).sum()),
                "null_rate": _ratio((mask & ~chosen).sum(), mask.sum()),
                "changed_P61": int((mask & (choice != indices["P61"])).sum()),
                "changed_P68": int((mask & (choice != indices["P68"])).sum()),
                "correct_support": int(hit.sum()),
                "wrong_selected": int((valid & chosen & ~hit).sum()),
                "precision_identified": _ratio(hit.sum(), (valid & chosen).sum()),
                "support_wins_P68": int((hit & ~old).sum()),
                "support_losses_P68": int((mask & old & ~hit).sum()),
                "both_endpoints": int((mask & correct[name]).sum()),
                "both_given_support": _ratio((hit & correct[name]).sum(), hit.sum()),
            }
            if name in capture.BASELINES and scope != original["selectors"][capture.BASELINES[name]]:
                raise ValueError("Changed P76 selector counts")
            result["selectors"][name] = scope
        result["paired_endpoint_changes"] = {
            name: {
                "wins": int((mask & correct["matched"] & ~ok).sum()),
                "losses": int((mask & ~correct["matched"] & ok).sum()),
                "both_endpoints": int((mask & ok).sum()),
            }
            for name, ok in (correct | {"oracle_support": support_ok & observed}).items() if name != "matched"
        }
        roles[key] = result
    histories = {}
    for label, group in (
        ("same", both & (gold[left] == gold[right])),
        ("different", both & (gold[left] != gold[right])),
        ("unidentified", ~both),
    ):
        selectors = {}
        for name, choice in indices.items():
            a, b = choice[left], choice[right]
            pair_ok = exact[name][left] & exact[name][right]
            result = {
                "both_selected": int((group & (a >= 0) & (b >= 0)).sum()),
                "same_choice": int((group & (a >= 0) & (a == b)).sum()),
                "both_supports": int((group & pair_ok).sum()),
            }
            if name in capture.BASELINES and result != baseline["histories"][label]["selectors"][capture.BASELINES[name]]:
                raise ValueError("Changed same-history evidence comparison")
            selectors[name] = result | {
                "primary_wins": int((group & aligned & ~pair_ok).sum()),
                "primary_losses": int((group & ~aligned & pair_ok).sum()),
            }
        histories[label] = {"n": int(group.sum()), "selectors": selectors}
    return {"unit": "prompt_once", "strata": roles, "histories": histories}


def _paired(panel, audit, legacy, alignment, reference, previous):
    from scripts import v6_update_choice_score as old

    grade = old.grade
    if not np.array_equal(audit["digests"], capture.frozen.digests(old.run.inputs.data.blind(panel))):
        raise ValueError("P79 paired request order changed")
    gold, roles, targets = old._labels(panel, audit | alignment)
    labels = np.where(targets >= 0, 2 * targets - 1, 0)
    pairs = alignment["prompt"].reshape(-1, 2)
    diagnostics = support_report(audit, legacy, gold, labels, roles, pairs, reference["selection"])
    table = capture.paired_table(audit, legacy, alignment)
    mask = alignment["available"]
    table["oracle_support"] = old.capture.blend(alignment, _oracle(audit, gold), mask)
    directions = np.broadcast_to(np.array([0.0, 1.0], np.float32), mask.shape)
    table["oracle_cue"] = old.capture.blend(
        alignment | {"posterior": directions}, capture.edges(audit, legacy)["matched"], mask,
    )
    key, frames = grade._key(panel)
    weights = grade._bootstrap()
    arms, units, coverage = {}, {}, {}
    denominators = previous["denominators"]
    for arm, item in table.items():
        values, ties = grade._play(arm, item, key, frames)
        values, ties = values[:1], ties[:1]
        stats, counts = old.prior._measure(values, ties, key)
        hits = (values >= 0) & (values == key)
        for suffix, rows in (("", hits), ("_ties_fail", hits & ~ties)):
            for metric, event in old.crossing._crossings(rows).items():
                stats["metrics"][metric + suffix] = grade._summary(event)
                counts[metric + suffix] = grade._counts(event)[0]
        if {k: value["n"] for k, value in stats["metrics"].items()} != denominators:
            raise ValueError("Changed P68 action denominators")
        stats["actor_intervals"] = grade._intervals(weights, counts, denominators)
        arms[arm], units[arm] = stats, counts
        answered = grade._groups((values >= 0) & ~ties)["scored"]
        correct = grade._groups(hits & ~ties)["scored"]
        coverage[arm] = {
            "n": answered.size, "valid_nonzero": int(answered.sum()),
            "accuracy_given_nonzero": _ratio(correct.sum(), answered.sum()),
            "unconditional_ties_fail": _ratio(correct.sum(), answered.size),
        }
    delta = {
        arm: grade._intervals(weights, {k: units["matched"][k] - v for k, v in counts.items()}, denominators)
        for arm, counts in units.items() if arm != "matched"
    }
    report = old.crossing._compact({"arms": arms, "matched_minus": delta})
    if (
        any(report["arms"][name] != previous["arms"][key] for name, key in capture.frozen.ORIGINAL.items())
        or any(report["arms"][name] != reference["arms"][key] for name, key in capture.BASELINES.items())
    ):
        raise ValueError("Changed P68 or P76 paired reference")
    return report | {"selection": diagnostics, "coverage": coverage}


def _transfer(audit, legacy, alignment, reference):
    from scripts import v6_update_transfer as transfer

    fields = run.committed(transfer.PLAN)["score"]["paired"]
    fields = tuple(dict.fromkeys([*fields, "exception_joint8", "reversal4", "override_answer_flip"]))
    counts = run.committed(transfer.PLAN.with_name("fresh_requests_plan.json"))["metrics"]["n_per_actor"]
    messages, keys = transfer.panel.blind(), transfer.panel.key()
    gold, signs, roles, pairs = prior._transfer_labels(audit, alignment, messages, keys)
    diagnostics = support_report(audit, legacy, gold, signs, roles, pairs, reference["selection"])
    select = alignment["topic"]
    cues = {key: alignment[key] for key in run.prior.CUES}
    table = capture.transfer_table(audit, legacy, alignment)
    values = transfer.interventions(capture.edges(audit, legacy)["matched"], select, cues, table["matched"])
    values.update({name: item["matched"] for name, item in table.items() if name != "matched"})
    values["oracle_support"] = transfer.prior.decide(_oracle(audit, gold), select, cues["matched"])
    groups, rates = transfer.evaluate(values, fields, counts)
    prior._parity(groups, transfer)
    for group, record in groups.items():
        if any(
            record["arms"][name] != reference["groups"][group]["arms"][key]
            for name, key in capture.BASELINES.items()
        ):
            raise ValueError("Changed P76 transfer baseline")
    coverage = {}
    for arm, item in groups["all"]["arms"].items():
        metrics = item["metrics"]
        scored = metrics["scored"]
        count = scored["n"] - metrics["failures_to_answer"]["hits"]
        coverage[arm] = {
            "n": scored["n"], "valid_nonzero": count, "accuracy_given_nonzero": _ratio(scored["hits"], count),
            "unconditional_ties_fail": _ratio(scored["hits"], scored["n"]),
        }
    comparisons = {k: transfer.compare(rates["matched"], v) for k, v in rates.items() if k != "matched"}
    return {"groups": groups, "matched_minus": comparisons, "selection": diagnostics, "coverage": coverage}


def checks(panels):
    result = prior.checks(panels)
    diagnosis = panels["P59"]["selection"]
    individual = diagnosis["strata"]["scored"]["selectors"]["matched"]
    siblings = diagnosis["histories"]["different"]["selectors"]["P68"]
    return result | {
        "old_support_retention": all(
            panels[p]["selection"]["strata"]["scored"]["selectors"]["matched"]["support_losses_P68"] == 0
            for p in run.prior.PAIRED
        ),
        "support_acquisition": individual["support_wins_P68"] > individual["support_losses_P68"],
        "paired_support_acquisition": siblings["primary_wins"] > siblings["primary_losses"],
    }


def grade(*, save):
    if save and run.SCORE.exists():
        raise FileExistsError(run.SCORE)
    start = time.perf_counter()
    sealed, proof = run.verified()
    from scripts import v6_update_choice_score as old

    reference = run.committed(run.prior.SCORE)
    previous = run.committed(old.SCORE)
    if previous["predictions"] != run.sha(old.run.PRED) or reference["predictions"] != proof["p76_replay"]:
        raise ValueError("Missing P68 or P76 provenance")
    panels = {
        name: _paired(name, *sealed[name], reference["panels"][name], previous["panels"][name])
        for name in run.prior.PAIRED
    }
    panels["P59"] = _transfer(*sealed["P59"], reference["panels"]["P59"])
    if (
        proof["predictions"] != run.sha(run.PRED) or proof["source"] != run.preflight()["source"]
        or proof["fit"] != run.sha(run.FIT) or proof["p76_replay"] != run.sha(run.prior.PRED)
    ):
        raise ValueError("P79 sources or predictions changed during grading")
    flags = checks(panels)
    result = {
        **proof, "study": "P79", "panels": panels, "checks": flags,
        "evidence": all(value for key, value in flags.items() if key != "semantic_increment"),
        "exposure": "previously_scored_transfer", "promotion": False,
    }
    if save:
        result["grading"] = {"seconds": time.perf_counter() - start, "peak_rss_bytes": run.nli.rss()}
        run.write_once(run.SCORE, result)
    else:
        recorded = run.committed(run.SCORE)
        cost = recorded.pop("grading")
        if recorded != result or not 0 < cost["seconds"] < float("inf") or not 0 < cost["peak_rss_bytes"] <= run.nli.LIMIT:
            raise ValueError("P79 report or accounting did not replay")
    return result
