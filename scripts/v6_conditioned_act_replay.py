from __future__ import annotations

import numpy as np

from scripts import v6_reasoning_acts_replay as prior
from scripts import v6_reasoning_acts_text as public
from scripts.v6_conditioned_act_score import BLIND, FOCUS


DIRECT = np.asarray([[0, 6], [3, 9], [12, 18], [15, 21]])


def _contexts(ids):
    where = {bytes(key): index for index, key in enumerate(ids)}
    lines = [line for pair in public.PAIRS for line in pair]
    indices = np.full((10, 24), -1, np.int64)
    for messages in public.public_prompts():
        k = public.identity(messages)
        if k not in where:
            continue
        history, query = messages[1][1], messages[-1][1]
        instructions, first, suffix, second, rest = history.split('"')
        pending = rest.strip() if suffix.strip() == public.READY else suffix.strip()
        approved = first if suffix.strip() == public.READY else second
        mode = 2 if public.OVERRIDE in instructions else int(public.NEGATED in instructions)
        assignment = 2 * (lines.index(approved) % 2) + lines.index(first) % 2
        context = 12 * public.PENDING.index(pending) + 3 * assignment + mode
        indices[lines.index(query), context] = where[k]
    if (indices[:6] != -1).any() or not np.array_equal(np.sort(indices[6:].ravel()), np.arange(96)):
        raise ValueError("Independent text assignment failed")
    return indices


def _decisions(blind, predicted, rows, phrases, valid, truth):
    columns = _contexts(predicted["text_id"])[phrases - 1]
    result = {k: predicted[k][rows[..., None], columns[:, None]] for k in BLIND}
    ordered = np.asarray([sorted(group, key=lambda i: bytes(blind["id"][i])) for group in rows])
    donors = np.empty(rows.size, np.int64)
    donors[ordered] = ordered[:, [1, 2, 0]]
    result["cyclic_posterior"] = predicted["marginal"][donors[rows][..., None], columns[:, None]]
    tables = predicted["conditional.product"][columns].transpose(0, 2, 1, 3)
    top = np.sort(tables, axis=-1)
    result["true_act"] = np.where(top[..., -1] - top[..., -2] > 1e-10, tables.argmax(axis=-1), -1)
    result["true_act"][valid == 0] = -2
    result.update({
        name: prior._best(array)[rows] for name, array in blind.items()
        if name not in ("id", "full", "light")
    })
    result["question_statement_exchange"] = result["continuous"][:, [1, 0, 2]]
    result["oracle_act"] = truth
    for route in ("light", "full"):
        selected = prior._best(blind[route])[rows]
        decisions = np.take_along_axis(truth, np.maximum(selected, 0)[..., None], axis=1)
        decisions[(selected < 0)[..., None] & (np.arange(24) % 3 != 2)] = -1
        result["parsed_" + route] = decisions
    return result


def _verify_detail(good, same, choices, saved, include, actors, phrases):
    negative = good[:, :2, DIRECT + 1].all(axis=(1, 3))
    ready = (phrases - 1) % 2
    positions = np.arange(len(good))[:, None]
    questions = good[:, 1, DIRECT]
    controls = {
        "negated_strict4": negative,
        "both_polarities_strict8": same & negative,
        "strict6": good[:, :, DIRECT].all(axis=(1, 3)),
        "override_all_three": good[:, :, 2::3].all(axis=1),
        "override_accuracy": good[:, :, 2::3],
        "question_ready": questions[positions, np.arange(4), ready[:, None]],
        "question_not_ready": questions[positions, np.arange(4), 1 - ready[:, None]],
        "direct_accuracy": good[:, :, ::3],
        "all_actions": good,
        "statement_accuracy": good[:, 0, ::3],
        "question_accuracy": good[:, 1, ::3],
        "exclamation_accuracy": good[:, 2, ::3],
        "coverage": choices >= 0,
    }
    for key, bits in controls.items():
        prior._check(bits, include, actors, saved[key])
    for i, key in enumerate(("approval", "review")):
        prior._check(same[:, 2 * i:2 * i + 2], include, actors, saved["by_missing"][key])
    for i, key in enumerate(("forward", "reverse")):
        prior._check(same[:, i::2], include, actors, saved["by_order"][key])
    for phrase in np.unique(phrases):
        prior._check(same, include & (phrases == phrase), actors, saved["by_phrase"][str(phrase)])
    if saved["ties"] != int((choices[include] == -1).sum()) or saved["missing"] != int((choices[include] == -2).sum()):
        raise ValueError("Replay tie or missing count differs")


def reconcile(blind, key, predicted, results):
    if not np.array_equal(predicted["id"], blind["id"]):
        raise ValueError("Replay recording order differs")
    rows, (actors, phrases, valid, native) = prior._index(blind, key)
    truth = prior._visible_answers()[phrases - 1]
    choices = _decisions(blind, predicted, rows, phrases, valid, truth)
    masks = {"full": np.ones(len(rows), bool), "complete": valid == 1, "native_complete": valid + native == 2}
    for name, include in masks.items():
        panel = results["panels"][name]
        if (
            panel["groups"] != int(include.sum()) * 4 or panel["actors"] != len(set(actors[include]))
            or set(panel["metrics"]) != {*BLIND, "cyclic_posterior", "true_act"}
            or set(choices) != set(panel["metrics"]) | set(panel["reference_strict4"])
        ):
            raise ValueError("Replay panel differs")
        scores, strict = {}, {}
        for arm, values in choices.items():
            good = (values == truth) & (valid[:, None, None] == 1)
            same = good[:, :2, DIRECT].all(axis=(1, 3))
            if arm in panel["metrics"]:
                detail = panel["metrics"][arm]
                _verify_detail(good, same, values, detail, include, actors, phrases)
                reference = detail["strict4"]
            else:
                reference = panel["reference_strict4"][arm]
            scores[arm] = prior._check(same, include, actors, reference)
            strict[arm] = same[include]
        for focus in FOCUS:
            pairs = panel["paired"][focus]
            if set(pairs) != set(choices) - {focus}:
                raise ValueError("Missing paired comparisons")
            differences = {"continuous": scores[focus], **{"vs." + k: scores[k] for k in pairs}}
            prior._intervals(differences, {"vs." + k: v for k, v in pairs.items()})
            for other, comparison in pairs.items():
                delta = strict[focus].astype(np.int8) - strict[other].astype(np.int8)
                if (
                    comparison["wins"] != int((delta == 1).sum()) or comparison["losses"] != int((delta == -1).sum())
                    or comparison["n"] != delta.size
                ):
                    raise ValueError("Changed paired wins or losses")
    return {"panels": len(masks), "triplets": len(rows), "arms": len(choices), "actor_bootstrap": True, "verified": True}
