from __future__ import annotations

import numpy as np

from scripts import v6_act_transfer_score as extended_score
from scripts import v6_conditioned_act as reader
from scripts import v6_conditioned_act_score as prior
from scripts import v6_reasoning_acts_score as metrics
from scripts import v6_semantic_transfer as run
from scripts.v6_reasoning_acts_panel import panel


def reference(arm, older):
    for name, values in arm.items():
        source = (
            "conditional.product"
            if name == "conditional" and "conditional.product" in older
            else name
        )
        expected = older[source]
        if values.shape != expected.shape or values.dtype != expected.dtype:
            raise ValueError("Changed P60 shape or dtype")
        if name == "conditional":
            error = float(np.max(np.abs(values - expected)))
            if not np.isfinite(error) or error > 1e-10:
                raise ValueError("P60 conditional probabilities changed")
        elif not np.array_equal(values, expected):
            raise ValueError("Changed P60 decision or identity")
    return error


def agree(key, parsed):
    for field in ("rows", "targets", "all_rows", "all_targets"):
        if not np.array_equal(getattr(key, field), getattr(parsed, field)):
            raise ValueError("Panel enumeration and independent reparse disagree")
    return key


def keys(saved):
    from scripts import v6_natural_act_panel_key as natural

    hashes = saved["natural"]["text_id"]
    grid = agree(natural.panel(hashes), natural.recount(hashes))
    transfer = extended_score.verified_key(saved["transfer"]["text_id"])
    for name in ("targets", "all_targets"):
        if not np.array_equal(getattr(grid, name), getattr(transfer, name)):
            raise ValueError("Factorial targets differ between panels")
    return {"natural": grid, "transfer": transfer, "original": panel()}


def gates(arm, effects, original, limits):
    checks = {
        "matched": arm["strict4"]["mean"] >= limits["strict4"],
        "worst_style": min(x["mean"] for x in arm["style"]) >= limits["style"],
        "joint": arm["truth"]["joint"]["mean"] >= limits["truth_joint"],
        "override": arm["override_accuracy"]["mean"] >= limits["override"],
        "retention": original >= limits["noninferior_original_vs_p60"],
        **{
            "beats_" + name: effects[name]["interval"][0] > 0
            for name in limits["positive_lower_bound_against"]
        },
    }
    return checks | {"pass": all(checks.values())}


def extended(choices, data, grid, selected):
    labels = grid.all_targets.transpose(1, 6, 0, 2, 3, 4, 5)
    cube = choices[data.order].reshape(len(selected), *labels.shape)
    hits = cube == labels
    matched = np.argsort(grid.all_rows.ravel())[grid.rows] % 96
    local = np.take_along_axis(
        hits.reshape(len(selected), 4, 3, 4, 96),
        matched.transpose(1, 0, 2)[None, :, None],
        axis=-1,
    )
    local = local.reshape(len(selected), 4, 3, 4, 2, 2, 2, 3)
    info, direct = extended_score.matched(local, selected)
    info["truth"], joint = extended_score.truth(hits, selected)
    if not np.array_equal(
        extended_score.recount_matched(local), direct
    ) or not np.array_equal(extended_score.recount_truth(hits), joint):
        raise ValueError("Inconsistent counterfactual grouping")
    info["accuracy"] = metrics._measurement(hits, selected)[0]
    info["coverage"] = metrics._measurement(cube >= 0, selected)[0]
    info["ties"] = int((cube[selected] == -1).sum())
    info["missing"] = int((cube[selected] == -2).sum())
    return info, direct, joint


def original(choices, data, grid, selected):
    labels = grid.targets[6:].transpose(0, 2, 1).reshape(4, 3, 2, 2, 2, 3)
    cube = choices[data.order].reshape(len(selected), *labels.shape)
    hits = cube == labels
    info, direct = metrics._detail(hits, cube, selected, data.phrases)
    if not np.array_equal(
        extended_score.recount_matched(hits[:, :, :, None])[:, :, 0], direct
    ):
        raise ValueError("Inconsistent original assignments")
    info["accuracy"] = info.pop("all_actions")
    return info, direct, None


def original_columns(saved, data, grid, controls):
    if not np.array_equal(data.bank["id"], saved["id"]):
        raise ValueError("Original acoustic alignment changed")
    columns = prior.align(grid, saved)[data.phrase.astype(int) - 7]
    routed = {}
    for name in controls:
        choices = saved[name]
        if (
            choices.shape != (data.count, 96)
            or choices.dtype != np.int8
            or choices.min() < -2
            or choices.max() > 3
            or not ((choices == -2) == ~data.valid[:, None]).all()
        ):
            raise ValueError("Invalid original decision trace")
        routed[name] = np.take_along_axis(choices, columns, axis=1)
    swap = np.empty(data.count, np.int64)
    swap[data.order] = data.order[:, :, [1, 0, 2]]
    oracle = reader.choose(saved["conditional"])[columns, data.acts[:, None]]
    return routed | {
        "cyclic_posterior": routed["marginal"][data.donors()],
        "swap_S_Q": routed["marginal"][swap],
        "true_act": np.where(data.valid[:, None], oracle, -2),
    }


def effects(rows, selected):
    main = {name: arms["marginal"] for name, arms in rows.items() if name != "semantic"}
    return extended_score.paired(rows["semantic"] | main, selected)["marginal"]


def report(config, saved, data, grid, is_original):
    align = original_columns if is_original else extended_score.aligned
    evaluate = original if is_original else extended
    predictions = {
        name: align(run.reader_view(saved, name), data, grid, config["controls"])
        for name in config["arms"]
    }
    result = {}
    for name, selected in data.selections.items():
        arms, strict, truth = {}, {}, {}
        for model, decisions in predictions.items():
            arms[model], strict[model], truth[model] = {}, {}, {}
            for route, choices in decisions.items():
                info, direct, joint = evaluate(choices, data, grid, selected)
                strict[model][route] = direct
                truth[model][route] = joint
                if route != "marginal" or model != "semantic":
                    info = {
                        k: info[k]
                        for k in (
                            "strict4",
                            "both_polarities_strict8",
                            "override_accuracy",
                            "accuracy",
                            "coverage",
                            "ties",
                            "missing",
                        )
                    }
                    if joint is not None:
                        info["joint"] = metrics._measurement(joint, selected)[0]
                arms[model][route] = info
        row = {
            "arms": arms,
            "actors": int(selected.any(axis=1).sum()),
            "triplets": int(selected.sum()),
            "paired": effects(strict, selected),
        }
        if not is_original:
            row["paired_truth"] = effects(truth, selected)
        result[name] = row
    return result


def score(config, saved, data, old, transfer, base, prior_transfer):
    accuracy_check = {
        "original": reference(run.reader_view(saved["original"], "p60"), old),
        "transfer": reference(run.reader_view(saved["transfer"], "p60"), transfer),
    }
    panels = {
        name: report(config, saved[name], data, grid, name == "original")
        for name, grid in keys(saved).items()
    }
    for name in data.selections:
        for code, earlier in (
            ("original", base["panels"][name]["metrics"]),
            ("transfer", prior_transfer["panels"][name]["arms"]),
        ):
            for arm in config["controls"]:
                if (
                    panels[code][name]["arms"]["p60"][arm]["strict4"]
                    != earlier[arm]["strict4"]
                ):
                    raise ValueError("Changed original strict metrics")
    main = panels["natural"]["full"]
    gain = panels["original"]["full"]["paired"]["p60"]["gain"]
    checks = gates(
        main["arms"]["semantic"]["marginal"], main["paired"], gain, config["gate"]
    )
    return {"panels": panels, "gates": checks, "conditional_max_delta": accuracy_check}
