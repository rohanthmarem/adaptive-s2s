from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts import v6_conditioned_act as policy
from scripts import v6_reasoning_acts_score as metrics
from scripts import v6_semantic_transfer as baseline
from scripts import v6_semantic_transfer_score as grade
from scripts import v6_support_act as model
from scripts.v6_semantic_act_encoder import rss


def _labels(p):
    return policy.choose(np.stack([1.0 - p, p], axis=-1))


@dataclass(frozen=True, slots=True)
class Axes:
    columns: np.ndarray
    matched: np.ndarray
    windows: np.ndarray
    targets: np.ndarray
    mode: np.ndarray
    facts: np.ndarray

    def positions(self, index):
        found = np.argsort(self.columns.ravel())[index]
        width = self.columns.size // len(self.columns)
        if not np.array_equal((found // width).reshape(len(index), -1), np.broadcast_to(
            np.arange(len(index))[:, None], (len(index), index.size // len(index))
        )):
            raise ValueError("Query axis crossed into another item")
        return (found % width).reshape(len(index), -1)


def _concepts(columns, matched, targets, table):
    modes = np.empty(len(targets), np.int64)
    modes[columns] = np.arange(3)
    actual = targets[matched[..., 0], 1]
    cleared = actual == table[0, 1, 1].argmax()
    missing = np.indices(cleared.shape)[-3]
    bits = np.where(cleared[..., None], 1, np.array([[0, 1], [1, 0]])[missing])
    known = np.repeat(bits[..., None, :], 3, axis=-2)
    if columns.ndim == 5:
        facts = np.empty((len(targets), 2), np.int64)
        facts[matched] = known
    else:
        index = np.empty(len(targets), np.int64)
        for i, block in enumerate(columns):
            index[block] = np.indices(block.shape)[1 + i % 2]
        codes = {}
        for status in range(4):
            values = np.unique(known[index[matched] == status], axis=0)
            if len(values) > 1:
                raise ValueError("Inconsistent matched status")
            if len(values):
                codes[status] = tuple(values[0])
        if set(codes.values()) != {(1, 1), (0, 1), (1, 0)} or len(codes) != 3:
            raise ValueError("Two independent single-requirement contrasts required")
        facts = np.array([codes.get(i, (0, 0)) for i in range(4)])[index]
    oracle = model.compose(table, np.eye(3)[modes], facts.prod(axis=1))
    if not np.array_equal(policy.choose(oracle), targets):
        raise ValueError("Training action table disagrees with a sealed target")
    return modes, facts


def make_axes(columns, matched, answers, table):
    n = columns.size
    if (
        columns.shape not in ((4, 2, 2, 2, 3), (4, 4, 4, 4, 2, 3))
        or matched.shape != (*columns.shape[:-4], 2, 2, 2, 3)
        or not np.array_equal(np.sort(columns.ravel()), np.arange(n))
        or len(np.unique(matched)) != matched.size or matched.min() < 0 or matched.max() >= n
        or answers.shape != (*columns.shape, 3)
    ):
        raise ValueError("Incomplete intervention axes")
    targets = np.empty((n, 3), np.int64)
    targets[columns] = answers
    mode, facts = _concepts(columns, matched, targets, table)
    local = columns[..., :2].copy()
    if columns.ndim == 6:
        local[1::2] = local[1::2].swapaxes(2, 3).copy()
    questions = np.moveaxis(local, 2, -2)
    windows = questions.reshape(*questions.shape[:-2], -1)
    axes = Axes(columns, matched, windows, targets, mode, facts)
    axes.positions(windows)
    axes.positions(matched)
    return axes


def axes_for(name, grid, saved, table):
    if name == "original":
        indices = grade.prior.align(grid, saved).reshape(4, 2, 2, 2, 3)
        return make_axes(indices, indices, grid.targets[-4:].reshape(*indices.shape, 3), table)
    answers = grid.all_targets.swapaxes(0, 1)
    columns = grid.all_rows.swapaxes(0, 1).reshape(*answers.shape[:-1])
    matched = grid.rows.swapaxes(0, 1).reshape(4, 4, 2, 2, 2, 3)
    return make_axes(columns, matched, answers, table)


def oracle_tables(item, axes, table):
    mode, probabilities = item["mode"], item["facts"]
    known = np.eye(3)[axes.mode]
    support = probabilities.prod(axis=-1)
    ready = axes.facts.prod(axis=-1)
    mass = mode[:, :2].sum(axis=1, keepdims=True)
    ordinary = np.divide(mode[:, :2], mass, out=np.full_like(mode[:, :2], 0.5), where=mass > 0)
    override = np.column_stack((ordinary * (1 - known[:, 2:]), known[:, 2]))
    direction = mode.copy()
    plain = axes.mode != 2
    direction[plain, :2] = known[plain, :2] * mass[plain]
    if (
        probabilities.shape != axes.facts.shape or mode.shape != known.shape
        or item["available"].dtype != np.bool_ or item["available"].shape != axes.mode.shape
        or not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any()
    ):
        raise ValueError("Invalid sealed concept evidence")
    variants = {
        "factor": (mode, support),
        "oracle_mode": (known, support),
        "oracle_support": (mode, ready),
        "oracle_permission": (mode, axes.facts[:, 0] * probabilities[:, 1]),
        "oracle_review": (mode, probabilities[:, 0] * axes.facts[:, 1]),
        "oracle_override": (override, support),
        "oracle_polarity": (direction, support),
        "oracle_all": (known, ready),
    }
    tables = {}
    for name, (intent, truth) in variants.items():
        scores = model.compose(table, intent, truth)
        if name != "oracle_all":
            scores[~item["available"]] = 0.25
        tables[name] = scores
    if (
        not np.allclose(tables["factor"], item["factor.conditional"], atol=1e-12, rtol=0)
        or not np.array_equal(policy.choose(tables["factor"]), policy.choose(item["factor.conditional"]))
        or not np.array_equal(policy.choose(tables["oracle_all"]), axes.targets)
    ):
        raise ValueError("Failed intervention consistency")
    return tables


def _confusion(prediction, target, size):
    counts = np.zeros((size, size + 1), np.int64)
    np.add.at(counts, (target, np.where(prediction < 0, size, prediction)), 1)
    return counts.tolist()


def text_audit(item, earlier, axes, tables):
    mode = policy.choose(item["mode"])
    support = _labels(item["facts"].prod(axis=1))
    facts = _labels(item["facts"])
    facts[~item["available"]] = -1
    support[~item["available"]] = -1
    ready = axes.facts.prod(axis=1)
    result = {
        "texts": len(mode), "absent_local": int((~item["available"]).sum()),
        "mode": _confusion(mode, axes.mode, 3), "support": _confusion(support, ready, 2),
        "permission": _confusion(facts[:, 0], axes.facts[:, 0], 2),
        "review": _confusion(facts[:, 1], axes.facts[:, 1], 2),
        "question_windows": axes.windows.size // axes.windows.shape[-1],
        "question_window_width": axes.windows.shape[-1], "known_act": {},
    }
    for name, table in (tables | {"P74B": earlier["semantic"]["conditional"], "P60": earlier["p60"]["conditional"]}).items():
        correct = policy.choose(table) == axes.targets
        questions = correct[:, 1][axes.windows]
        result["known_act"][name] = {
            "actions_correct": correct.sum(axis=0).tolist(), "joint_questions": int(questions.all(axis=-1).sum()),
            "question_hits": int(questions.sum()), "all_three": int(correct.all(axis=-1).sum()),
        }
    return result


def _local_hits(decisions, axes, order):
    chosen = decisions[order]
    hits = chosen == axes.targets[axes.columns].reshape(len(axes.columns), -1, 3).transpose(0, 2, 1)
    matched = np.take_along_axis(hits, axes.positions(axes.matched)[None, :, None], axis=3)
    matched = matched.reshape(*hits.shape[:3], *axes.matched.shape[1:])
    joint = np.take_along_axis(hits[:, :, 1], axes.positions(axes.windows)[None], axis=2)
    joint = joint.reshape(len(order), *axes.windows.shape).all(axis=-1)
    return {
        "strict4": matched[:, :, :2, ..., 0].all(axis=(2, -2)),
        "strict8": matched[:, :, :2, ..., :2].all(axis=(2, -3, -1)),
        "joint": joint,
        "override": matched[..., 2],
    }


def failure_partition(item, axes, known, marginal, valid, selected):
    windows = axes.windows
    shape = (*valid.shape, *((1,) * (known.ndim - 2)))
    present = np.broadcast_to(valid.reshape(shape), known.shape)
    mode = policy.choose(item["mode"]) == axes.mode
    support = _labels(item["facts"].prod(axis=1)) == axes.facts.prod(axis=1)
    text = policy.choose(item["factor.conditional"])[:, 1] == axes.targets[:, 1]
    if not np.array_equal(known, present & text[windows].all(axis=-1)):
        raise ValueError("Known-act question coverage changed")
    available = item["available"][windows].all(axis=-1)
    mode_ok, facts_ok = mode[windows].all(axis=-1), support[windows].all(axis=-1)
    failed = present & available & ~known
    buckets = {
        "missing_audio": ~present, "missing_evidence": present & ~available & ~known,
        "mode_only": failed & ~mode_ok & facts_ok, "support_only": failed & mode_ok & ~facts_ok,
        "mode_and_support": failed & ~mode_ok & ~facts_ok, "soft_composition": failed & mode_ok & facts_ok,
        "known_pass": known,
    }
    if not (sum(bits.astype(np.int8) for bits in buckets.values()) == 1).all():
        raise ValueError("Overlapping diagnosis groups")
    buckets.update(lost_after_routing=known & ~marginal, gained_after_routing=~known & marginal)
    return {"n": int(known[selected].size), **{k: int(v[selected].sum()) for k, v in buckets.items()}}


def _changes(main, old, selected):
    a, b = main[selected], old[selected]
    return {"wins": int((a & ~b).sum()), "losses": int((~a & b).sum()), "n": int(a.size)}


def _paired(main, groups, selected):
    means = {"continuous": metrics._measurement(main, selected)[1]}
    means.update({k: metrics._measurement(bits, selected)[1] for k, bits in groups.items()})
    return {k: effect | _changes(main, groups[k], selected) for k, effect in metrics._effects(means).items()}


def _strata(main, old, selected, extended):
    by_axis = {}
    for kind in ("strict4", "strict8", "joint"):
        a, b = main[kind], old[kind]
        names = (["style"] if extended else []) + ["other_status" if extended and kind == "joint" else "missing", "order"]
        views = {}
        for axis, label in enumerate(names, start=2):
            rows = []
            for index in range(a.shape[axis]):
                now, before = np.take(a, index, axis), np.take(b, index, axis)
                rows.append({
                    "main": metrics._measurement(now, selected)[0]["mean"],
                    "P74B": metrics._measurement(before, selected)[0]["mean"],
                    **_changes(now, before, selected),
                })
            views[label] = rows
        all_groups = [x for group in views.values() for x in group]
        cells = []
        for coordinates in np.ndindex(a.shape[2:]):
            selector = (slice(None), slice(None), *coordinates)
            cells.append((
                metrics._measurement(a[selector], selected)[0]["mean"],
                metrics._measurement(b[selector], selected)[0]["mean"],
            ))
        by_axis[kind] = {
            "groups": views,
            "worst": min(x["main"] for x in all_groups),
            "worst_delta": min(x["main"] - x["P74B"] for x in all_groups),
            "crossed": {
                "cells": len(cells), "worst": min(a for a, _ in cells), "P74B_worst": min(b for _, b in cells),
                "worst_delta": min(a - b for a, b in cells), "degraded": sum(a < b for a, b in cells),
            },
        }
    return by_axis


def _measures(bits, selected):
    return {k: metrics._measurement(v, selected)[0] for k, v in bits.items()}


def _check(observed, values, original):
    if (
        observed["strict4"] != values["strict4"]
        or observed["both_polarities_strict8"] != values["strict8"]
        or observed["override_accuracy"] != values["override"]
        or not original and values["joint"] != observed.get("joint", observed.get("truth", {}).get("joint"))
    ):
        raise ValueError("Strict recount disagrees with P74B")


def _routes(config, item, earlier, axes, data, grid, blind, tables):
    original = axes.columns.ndim == 5
    align = grade.original_columns if original else grade.extended_score.aligned
    prior = {k: align(v, data, grid, config["controls"]) for k, v in earlier.items()}
    main = align(baseline.reader_view(item, "factor"), data, grid, config["controls"])
    decisions = {"factor": main["marginal"], **{k: v for k, v in main.items() if k != "marginal"}}
    for name in model.ARMS[1:]:
        arm = baseline.reader_view(item, name)
        decisions[name] = align(arm, data, grid, ("marginal",))["marginal"]
    for label, arm in (("P74B", "semantic"), ("P60", "p60")):
        decisions[label] = prior[arm]["marginal"]
        decisions[label + "_true_act"] = prior[arm]["true_act"]
    truth = tables["oracle_all"]
    actions = np.concatenate([
        policy.route(truth[i:i + config["batch"]], blind["full"]) for i in range(0, len(truth), config["batch"])
    ], axis=1)
    oracle = {"conditional": truth, "marginal": actions, "id": item["id"], "text_id": item["text_id"]}
    decisions["oracle_text"] = align(oracle, data, grid, ("marginal",))["marginal"]
    return decisions


def _interventions(tables, axes, valid, selected):
    counted = {}
    for name, table in tables.items():
        correct = policy.choose(table)[:, 1] == axes.targets[:, 1]
        joint = correct[axes.windows].all(axis=-1)
        present = valid.reshape(*valid.shape, *((1,) * (joint.ndim - 1)))
        counted[name] = present & joint
    return {
        k: metrics._measurement(v, selected)[0] | _changes(v, counted["factor"], selected)
        for k, v in counted.items()
    }


def _summary(item, reference, axes, data, grid, decisions, tables, groups, selected):
    extended = axes.columns.ndim == 6
    measure = grade.extended if extended else grade.original
    scores = {k: _measures(v, selected) for k, v in groups.items()}
    detail = {}
    for name in ("factor", "true_act", "P74B", "P74B_true_act", "P60", "P60_true_act"):
        info, direct, joint = measure(decisions[name], data, grid, selected)
        if not np.array_equal(groups[name]["strict4"], direct) or (
            extended and not np.array_equal(groups[name]["joint"], joint)
        ):
            raise ValueError("Counterfactual axes changed")
        _check(info, scores[name], not extended)
        if name in ("factor", "true_act"):
            detail[name] = info
        else:
            reader = "semantic" if name.startswith("P74B") else "p60"
            route = "true_act" if name.endswith("_true_act") else "marginal"
            registered = reference["arms"][reader][route]
            _check(registered, scores[name], not extended)
            if any(v != info.get(k, scores[name]["joint"] if k == "joint" else None) for k, v in registered.items()):
                raise ValueError("P74B baseline did not reproduce")
    paired, known = {}, {}
    for kind in ("strict4", "strict8", "joint", "override"):
        controls = {k: bits[kind] for k, bits in groups.items() if k != "factor"}
        paired[kind] = _paired(groups["factor"][kind], controls, selected)
        known[kind] = _paired(groups["true_act"][kind], {"P74B_true_act": groups["P74B_true_act"][kind]}, selected)
    valid = data.valid[data.order[:, :, 1]]
    diagnoses = failure_partition(item, axes, groups["true_act"]["joint"], groups["factor"]["joint"], valid, selected)
    interventions = _interventions(tables, axes, valid, selected)
    if interventions["factor"]["correct"] != diagnoses["known_pass"]:
        raise ValueError("Inconsistent known-act diagnosis")
    return {
        "actors": int(selected.any(axis=1).sum()), "triplets": int(selected.sum()), "metrics": scores,
        "detail": detail, "paired": paired, "paired_known_act": known,
        "groups": _strata(groups["factor"], groups["P74B"], selected, extended),
        "groups_known_act": _strata(groups["true_act"], groups["P74B_true_act"], selected, extended),
        "known_act_failures": diagnoses, "known_act_substitution": interventions,
    }


def panel_report(name, config, item, earlier, registered, state, data, grid, blind):
    table = state["emissions"]
    axes = axes_for(name, grid, item, table)
    tables = oracle_tables(item, axes, table)
    decisions = _routes(config, item, earlier, axes, data, grid, blind, tables)
    groups = {key: _local_hits(v, axes, data.order) for key, v in decisions.items()}
    result = {
        "text": text_audit(item, earlier, axes, tables),
        "joint_definition": "both_polarities_two_assignments" if name == "original" else "both_polarities_four_target_states",
        "selections": {},
    }
    for key, mask in data.selections.items():
        result["selections"][key] = _summary(
            item, registered[key], axes, data, grid, decisions, tables, groups, mask
        )
        rss()
    return result


def checks(panels, limits):
    full = {name: report["selections"]["full"] for name, report in panels.items()}
    main = full["natural"]
    info = main["detail"]["factor"]
    return {
        "positive_lower_bound_joint": main["paired"]["joint"]["P74B"]["interval"][0] > 0,
        "positive_lower_bound_strict8": main["paired"]["strict8"]["P74B"]["interval"][0] > 0,
        "original_retention": full["original"]["paired"]["strict4"]["P74B"]["gain"] >= -0.05,
        "transfer_retention": full["transfer"]["paired"]["strict4"]["P74B"]["gain"] >= -0.05,
        "P74B_absolute": {
            "strict4": info["strict4"]["mean"] >= limits["strict4"],
            "worst_style": min(v["mean"] for v in info["style"]) >= limits["style"],
            "truth": info["truth"]["joint"]["mean"] >= limits["truth_joint"],
            "override": info["override_accuracy"]["mean"] >= limits["override"],
        },
    }


def score(config, current, previous, registered, state, data, blind):
    grids = grade.keys(current)
    panels = {
        name: panel_report(
            name, config, current[name], previous[name], registered["panels"][name], state, data, grid, blind
        )
        for name, grid in grids.items()
    }
    return {"panels": panels, "checks": checks(panels, config["gate"])}
