from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from scripts import v6_scope_choice as model
from scripts import v6_scope_choice_capture as capture
from scripts import v6_scope_choice_run as run


def _ratio(a, b):
    return float(a / b) if b else None


def _oracle(audit, gold):
    return capture.gather(audit, np.where(gold >= 0, gold, audit["indices"][:, 0]))


def support_report(audit, gold, targets, strata, pairs):
    capture.validate(audit)
    n = len(audit["indices"])
    if (
        targets.shape != (n, 2) or not np.isin(targets, (-1, 0, 1)).all()
        or (np.any(targets == 0, axis=1) != np.all(targets == 0, axis=1)).any()
        or gold.shape != (n,) or gold.dtype != np.int64 or strata.shape != (n,)
        or (gold < -1).any() or (gold >= np.diff(audit["offsets"])).any()
        or pairs.shape != (n // 2, 2) or pairs.dtype.kind not in "iu"
        or not np.array_equal(np.sort(pairs.ravel()), np.arange(n))
    ):
        raise ValueError("Misaligned postseal labels, interventions or pairs")
    known = (targets != 0).all(axis=1)
    identified = gold >= 0
    if np.any(identified & ~known):
        raise ValueError("No-rule rows cannot identify a support")
    left, right = pairs.T
    choices = dict(zip(model.SELECTORS, audit["indices"].T, strict=True))
    if not np.array_equal(choices["no_request"][left], choices["no_request"][right]):
        raise ValueError("Request-blind selector changed across identical histories")
    edges = capture.edges(audit)
    true = _oracle(audit, gold)
    label_ok = identified & (np.sign(true) == targets).all(axis=1)
    repeated = np.repeat(targets, np.diff(audit["offsets"]), axis=0)
    possible = (np.sign(audit["candidates"]) == repeated).all(axis=1)
    attainable = known & np.logical_or.reduceat(possible, audit["offsets"][:-1])
    covered = identified[left] & identified[right]
    report = {}
    for label, rows in {"scored": known, **{s: strata == s for s in sorted(set(strata.tolist()))}}.items():
        valid = rows & identified
        result = {
            "n": int(rows.sum()), "identified": int(valid.sum()),
            "unidentified": int((rows & known & ~identified).sum()),
            "unidentified_rate": _ratio((rows & known & ~identified).sum(), (rows & known).sum()),
            "both_on_identified_support": int((rows & label_ok).sum()),
            "any_candidate_both": int((rows & attainable).sum()), "selectors": {},
        }
        for arm, selected in choices.items():
            chosen = rows & (selected >= 0)
            aligned = valid & (selected == gold)
            prior = valid & (choices["P68"] == gold)
            correct = rows & known & (np.sign(edges[arm]) == targets).all(axis=1)
            result["selectors"][arm] = {
                "selected": int(chosen.sum()), "null_rate": _ratio((rows & ~chosen).sum(), rows.sum()),
                "changed_P61": int((rows & (selected != choices["P61"])).sum()),
                "changed_P68": int((rows & (selected != choices["P68"])).sum()),
                "correct_support": int(aligned.sum()), "wrong_selected": int((valid & chosen & ~aligned).sum()),
                "precision_identified": _ratio(aligned.sum(), (valid & chosen).sum()),
                "support_wins_P68": int((aligned & ~prior).sum()), "support_losses_P68": int((prior & ~aligned).sum()),
                "both_endpoints": int(correct.sum()), "both_given_support": _ratio((correct & aligned).sum(), aligned.sum()),
            }
        report[label] = result
    histories = {}
    for kind, mask in (
        ("same", covered & (gold[left] == gold[right])),
        ("different", covered & (gold[left] != gold[right])),
        ("unidentified", ~covered),
    ):
        data = {"n": int(mask.sum()), "selectors": {}}
        for arm, selected in choices.items():
            a, b = selected[left], selected[right]
            data["selectors"][arm] = {
                "both_selected": int((mask & (a >= 0) & (b >= 0)).sum()),
                "same_choice": int((mask & (a >= 0) & (a == b)).sum()),
                "both_supports": int((mask & covered & (a == gold[left]) & (b == gold[right])).sum()),
            }
        histories[kind] = data
    return {"unit": "prompt_once", "strata": report, "histories": histories}


def _paired(panel, audit, alignment, reference):
    from scripts import v6_update_choice_score as prior

    grade = prior.grade
    if not np.array_equal(audit["digests"], capture.digests(prior.run.inputs.data.blind(panel))):
        raise ValueError("Different original request order")
    gold, roles, targets = prior._labels(panel, audit | alignment)
    pairs = alignment["prompt"].reshape(-1, 2)
    labels = np.where(targets >= 0, 2 * targets - 1, 0)
    diagnostics = support_report(audit, gold, labels, roles, pairs)
    table = capture.paired_table(audit, alignment)
    available = alignment["available"]
    table["oracle_support"] = prior.capture.blend(alignment, _oracle(audit, gold), available)
    directions = np.broadcast_to(np.array([0.0, 1.0], np.float32), available.shape)
    table["oracle_cue"] = prior.capture.blend(
        alignment | {"posterior": directions}, capture.edges(audit)["matched"], available,
    )
    key, frames = grade._key(panel)
    weights = grade._bootstrap()
    arms, units, coverage = {}, {}, {}
    for arm, item in table.items():
        values, ties = grade._play(arm, item, key, frames)
        values, ties = values[:1], ties[:1]
        stats, counts = prior.prior._measure(values, ties, key)
        hits = (values >= 0) & (values == key)
        for suffix, rows in (("", hits), ("_ties_fail", hits & ~ties)):
            for metric, event in prior.crossing._crossings(rows).items():
                stats["metrics"][metric + suffix] = grade._summary(event)
                counts[metric + suffix] = grade._counts(event)[0]
        n = {k: v["n"] for k, v in stats["metrics"].items()}
        if n != reference["denominators"]:
            raise ValueError("P68 denominator drift")
        stats["actor_intervals"] = grade._intervals(weights, counts, n)
        arms[arm], units[arm] = stats, counts
        answered = grade._groups((values >= 0) & ~ties)["scored"]
        correct = grade._groups(hits & ~ties)["scored"]
        coverage[arm] = {
            "n": answered.size, "valid_nonzero": int(answered.sum()),
            "accuracy_given_nonzero": _ratio(correct.sum(), answered.sum()),
            "unconditional_ties_fail": _ratio(correct.sum(), answered.size),
        }
    delta = {
        arm: grade._intervals(weights, {k: units["matched"][k] - v for k, v in counts.items()}, n)
        for arm, counts in units.items() if arm != "matched"
    }
    report = prior.crossing._compact({"arms": arms, "matched_minus": delta})
    for arm, old in capture.ORIGINAL.items():
        if report["arms"][arm] != reference["arms"][old]:
            raise ValueError("Original paired action score changed")
    return report | {"selection": diagnostics, "coverage": coverage}


def _transfer_labels(audit, alignment, messages, keys):
    from scripts.v6_contrast_choice_score import _support

    index = {k: i for i, k in enumerate(keys)}
    if (
        len(index) != len(keys) or len(keys) != len(messages)
        or not np.array_equal(audit["digests"], capture.digests(messages))
        or not np.array_equal(alignment["topic"], [k.topic for k in keys])
    ):
        raise ValueError("Different P59 public request order or postseal identifiers")
    pairs = np.asarray([(i, index[replace(k, topic=1)]) for i, k in enumerate(keys) if k.topic == 0], np.int64)
    texts = [model.local.parse(m) for m in messages]
    if (
        not np.array_equal(np.diff(audit["offsets"]), [len(s) for s, _ in texts])
        or any(texts[a][0] != texts[b][0] or texts[a][1] == texts[b][1] for a, b in pairs)
    ):
        raise ValueError("P59 paired histories or sentence boundaries disagree")
    scored = np.asarray([k.mode != "no_rule" for k in keys])
    signs = np.asarray([k.targets if valid else (0, 0) for k, valid in zip(keys, scored, strict=True)])
    if signs.shape != (len(keys), 2) or not np.isin(signs[scored], (-1, 1)).all():
        raise ValueError("P59 targets must be signed endpoint pairs")
    targets = np.where(scored[:, None], (signs + 1) // 2, -1).astype(np.int64)
    gold = _support(texts, targets)
    roles = np.array([f"{k.mode}_{k.role}" if valid else "no_rule" for k, valid in zip(keys, scored, strict=True)])
    return gold, signs, roles, pairs


def _parity(groups, prior):
    earlier = run.committed(prior.prior.SCORE)["groups"]
    published = run.committed(prior.SCORE)["groups"]
    for name, source in {"P58": earlier, **published}.items():
        for group, data in groups.items():
            original = source[group]
            expected = {k: v for k, v in original["arms"]["matched"].items() if k != "acoustic"}
            if data["actors"] != original["actors"] or data["arms"][name] != expected:
                raise ValueError("Changed P59 actor subset or matched score")


def _transfer(audit, alignment):
    from scripts import v6_update_transfer as prior

    fields = run.committed(prior.PLAN)["score"]["paired"]
    fields = tuple(dict.fromkeys([*fields, "exception_joint8", "reversal4", "override_answer_flip"]))
    counts = run.committed(prior.PLAN.with_name("fresh_requests_plan.json"))["metrics"]["n_per_actor"]
    messages, keys = prior.panel.blind(), prior.panel.key()
    gold, signs, roles, pairs = _transfer_labels(audit, alignment, messages, keys)
    diagnostics = support_report(audit, gold, signs, roles, pairs)
    select = alignment["topic"]
    cues = {k: alignment[k] for k in run.CUES}
    table = capture.transfer_table(audit, alignment)
    values = prior.interventions(capture.edges(audit)["matched"], select, cues, table["matched"])
    values.update({name: arm["matched"] for name, arm in table.items() if name != "matched"})
    values["oracle_support"] = prior.prior.decide(_oracle(audit, gold), select, cues["matched"])
    groups, rates = prior.evaluate(values, fields, counts)
    _parity(groups, prior)
    comparisons = {k: prior.compare(rates["matched"], v) for k, v in rates.items() if k != "matched"}
    coverage = {}
    for arm, data in groups["all"]["arms"].items():
        metrics = data["metrics"]
        scored = metrics["scored"]
        count = scored["n"] - metrics["failures_to_answer"]["hits"]
        coverage[arm] = {
            "n": scored["n"], "valid_nonzero": count, "accuracy_given_nonzero": _ratio(scored["hits"], count),
        }
    return {"groups": groups, "matched_minus": comparisons, "selection": diagnostics, "coverage": coverage}


def transfer_postseal():
    panels, _ = run.verified()
    return _transfer(*panels["P59"])


def checks(panels):
    transfer = panels["P59"]["matched_minus"]
    retention = ("strict4", "joint8", "fixed", "exception", "override16")
    return {
        "exception_joint8": transfer["P68"]["exception_joint8"]["interval"][0] > 0,
        "joint8": all(transfer[k]["joint8"]["interval"][0] > 0 for k in capture.ORIGINAL),
        "retention": all(transfer["P68"][k]["interval"][0] >= 0 for k in ("fixed", "override", "licensed")),
        "paired_retention": all(
            panels[name]["matched_minus"]["P68"][k + suffix][0] >= 0
            for name in run.PAIRED for k in retention for suffix in ("", "_ties_fail")
        ),
        "semantic_increment": all(
            transfer[k]["exception_joint8"]["interval"][0] > 0 for k in ("lexical", "no_nli")
        ),
    }


def grade(*, save):
    if save and run.SCORE.exists():
        raise FileExistsError(run.SCORE)
    start = time.perf_counter()
    sealed, proof = run.verified()
    from scripts import v6_update_choice_score as original

    reference = run.committed(original.SCORE)
    if reference["predictions"] != run.sha(original.run.PRED):
        raise ValueError("Original paired score lineage changed")
    panels = {name: _paired(name, *sealed[name], reference["panels"][name]) for name in run.PAIRED}
    panels["P59"] = _transfer(*sealed["P59"])
    if proof["predictions"] != run.sha(run.PRED) or proof["source"] != run.preflight()["source"]:
        raise ValueError("P76 predictions or code changed during grading")
    result = {
        **proof, "study": "P76", "panels": panels, "checks": checks(panels),
        "exposure": "previously_graded_panels", "promotion": False,
    }
    if save:
        result["grading"] = {"seconds": time.perf_counter() - start, "peak_rss_bytes": run.nli.rss()}
        run.write_once(run.SCORE, result)
    else:
        recorded = run.committed(run.SCORE)
        cost = recorded.pop("grading")
        if recorded != result or not 0 < cost["seconds"] < float("inf") or not 0 < cost["peak_rss_bytes"] <= run.nli.LIMIT:
            raise ValueError("Changed grade or invalid cost")
    return result
