from __future__ import annotations

import numpy as np

from scripts import v6_conditioned_act as reader
from scripts import v6_conditioned_act_score as prior
from scripts import v6_reasoning_acts_score as metrics
from scripts.v6_reasoning_acts_panel import panel


def recount_matched(hits):
    count = hits[:, :, :2, ..., 0].sum(axis=(2, 5))
    return count == 4


def recount_truth(hits):
    outcomes = []
    for p in range(hits.shape[1]):
        counts = hits[:, p, 1, ..., :2].sum(axis=(2 + p % 2, 5))
        outcomes.append(counts == 8)
    return np.stack(outcomes, axis=1)


def matched(hits, selected):
    def metric(bits):
        return metrics._measurement(bits, selected)[0]

    direct = hits[:, :, :2, ..., 0].all(axis=(2, 5))
    inverse = hits[:, :, :2, ..., 1].all(axis=(2, 5))
    result = {
        "strict4": metric(direct),
        "inverse_strict4": metric(inverse),
        "both_polarities_strict8": metric(direct & inverse),
        "strict6": metric(hits[..., 0].all(axis=(2, 5))),
        "override_all_three": metric(hits[..., 2].all(axis=2)),
        "override_accuracy": metric(hits[..., 2]),
        "joint_styles": metric(direct.all(axis=2)),
        "style": [metric(direct[:, :, i]) for i in range(4)],
        "layout": [metric(direct[:, :, i::2]) for i in range(2)],
        "frame": [metric(direct[:, :, 2 * i : 2 * i + 2]) for i in range(2)],
        "order": [metric(direct[..., i]) for i in range(2)],
        "missing_requirement": [metric(direct[..., i, :]) for i in range(2)],
    }
    return result, direct


def truth(hits, selected):
    def metric(bits):
        return metrics._measurement(bits, selected)[0]

    questions = hits[:, :, 1, ..., :2].copy()
    questions[:, 1::2] = questions[:, 1::2].swapaxes(3, 4).copy()
    groups = questions.all(axis=3)
    joint = groups.all(axis=-1)
    return {
        "joint": metric(joint),
        "direct": metric(groups[..., 0]),
        "inverse": metric(groups[..., 1]),
        "questions": metric(questions),
        "per_target_status": [metric(questions[:, :, :, value]) for value in range(4)],
        "equal_status": metric(questions.diagonal(axis1=3, axis2=4)),
        "both_cleared": metric(questions[:, :, :, 3, 3]),
        "both_blocked": metric(questions[:, :, :, :3, :3]),
        "group_by_order": [metric(joint[..., i]) for i in range(2)],
        "group_by_style": [metric(joint[:, :, i]) for i in range(4)],
    }, joint


def paired(groups, selected):
    means = {k: metrics._measurement(v, selected)[1] for k, v in groups.items()}
    result = {}
    for focus in prior.FOCUS:
        effects = metrics._effects(
            {
                "continuous": means[focus],
                **{k: v for k, v in means.items() if k != focus},
            }
        )
        comparisons = {}
        for arm, effect in effects.items():
            main = groups[focus][selected]
            other = groups[arm][selected]
            comparisons[arm] = {
                **effect,
                "wins": int((main & ~other).sum()),
                "losses": int((~main & other).sum()),
                "n": int(main.size),
            }
        result[focus] = comparisons
    return result


def gates(info, effects, minimum):
    checks = {
        "absolute_macro": info["strict4"]["mean"] >= minimum["absolute_macro"],
        "worst_style": min(x["mean"] for x in info["style"]) >= minimum["worst_style"],
        "retention": effects["P60.marginal"]["gain"] >= minimum["retention_delta"],
        "truth_table": info["truth"]["joint"]["mean"]
        >= minimum["question_truth_table_both_polarities"],
        **{
            "beats_" + arm: effects[arm]["interval"][0] > 0
            for arm in minimum["positive_lower_bound_vs"]
        },
    }
    return checks | {"pass": all(checks.values())}


def verified_key(hashes):
    from scripts import v6_act_transfer_panel_key as key

    grid = key.panel(hashes)
    independent = key.recount(hashes)
    for name in ("rows", "all_rows", "targets", "all_targets"):
        if not np.array_equal(getattr(grid, name), getattr(independent, name)):
            raise ValueError("Disagreement between enumerated and visible-message keys")
    if not np.array_equal(
        grid.targets, np.broadcast_to(panel().targets[6:], grid.targets.shape)
    ):
        raise ValueError("Original and new matched key differ")
    return grid


def aligned(predicted, data, grid, arms):
    if not np.array_equal(predicted["id"], data.bank["id"]):
        raise ValueError("Changed P54C audio alignment")
    phrase = data.phrase.astype(int) - 7
    columns = grid.all_rows.swapaxes(0, 1).reshape(4, 384)[phrase]
    full = {}
    for name in arms:
        choices = predicted[name]
        if (
            choices.shape != (len(phrase), 1536)
            or choices.dtype != np.int8
            or choices.min() < -2
            or choices.max() > 3
            or not np.array_equal(
                choices == -2, np.broadcast_to(~data.valid[:, None], choices.shape)
            )
        ):
            raise ValueError("Invalid anonymous transfer decisions")
        full[name] = np.take_along_axis(choices, columns, axis=1)
    full["cyclic_posterior"] = full["marginal"][data.donors()]
    swap = np.empty(len(phrase), np.int64)
    swap[data.order] = data.order[:, :, [1, 0, 2]]
    full["swap_S_Q"] = full["marginal"][swap]
    oracle = reader.choose(predicted["conditional"])[columns, data.acts[:, None]]
    full["true_act"] = np.where(data.valid[:, None], oracle, -2)
    return full


def old_strict(old, data, selected, reference):
    grid = panel()
    decisions, _ = prior.new_decisions(data, old, grid)
    target = grid.targets[6:].transpose(0, 2, 1).reshape(4, 3, 2, 2, 2, 3)
    result = {}
    for arm in prior.FOCUS:
        actions = decisions[arm][data.order].reshape(-1, 4, 3, 2, 2, 2, 3)
        strict = (actions == target)[:, :, :2, ..., 0].all(axis=(2, 4))
        if metrics._measurement(strict, selected)[0] != reference[arm]["strict4"]:
            raise ValueError("P60 score drift")
        result["P60." + arm] = np.repeat(strict[:, :, None], 4, axis=2)
    return result


def score(saved, data, old, previous, config, sizes):
    grid = verified_key(saved["text_id"])
    full = aligned(saved, data, grid, config["predict"]["arms"])
    labels = grid.all_targets.transpose(1, 6, 0, 2, 3, 4, 5)
    matched_indices = np.argsort(grid.all_rows.ravel())[grid.rows] % 96
    reports = {}
    for name, selected in data.selections.items():
        count = int(selected.sum())
        counts = {
            "triplets": count,
            "actors": int(selected.any(axis=1).sum()),
            "matched_groups": 16 * count,
            "all_actions": 1152 * count,
        }
        if counts != sizes[name]:
            raise ValueError("Changed actors or missing triplets")
        strict = old_strict(old, data, selected, previous[name]["metrics"])
        arms, complete = {}, {}
        for arm, values in full.items():
            cube = values[data.order].reshape(len(selected), *labels.shape)
            all_hits = cube == labels
            index = matched_indices.transpose(1, 0, 2)[None, :, None]
            hits = np.take_along_axis(
                all_hits.reshape(len(selected), 4, 3, 4, 96), index, axis=4
            )
            hits = hits.reshape(len(selected), 4, 3, 4, 2, 2, 2, 3)
            info, strict[arm] = matched(hits, selected)
            info["truth"], complete[arm] = truth(all_hits, selected)
            if not np.array_equal(
                recount_matched(hits), strict[arm]
            ) or not np.array_equal(recount_truth(all_hits), complete[arm]):
                raise ValueError("Incorrect strict grouping")
            info["coverage"] = metrics._measurement(cube >= 0, selected)[0]
            info["ties"] = int((cube[selected] == -1).sum())
            info["missing"] = int((cube[selected] == -2).sum())
            info["accuracy"] = metrics._measurement(all_hits, selected)[0]
            arms[arm] = info
        comparisons = paired(strict, selected)
        reports[name] = {
            **counts,
            "arms": arms,
            "paired": comparisons,
            "paired_truth": paired(complete, selected),
        }
    overall = reports["full"]
    return {
        "panels": reports,
        "gates": gates(
            overall["arms"]["marginal"],
            overall["paired"]["marginal"],
            config["postseal"]["minimum"],
        ),
    }
