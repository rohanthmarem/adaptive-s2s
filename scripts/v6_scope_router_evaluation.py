import json

import numpy as np

from scripts import run_v6_scope_router as job
from scripts import v6_scope_evaluation as legacy
from scripts import v6_scope_inputs as scope
from scripts import v6_scope_router_data as fresh
from scripts import v6_scope_router_inputs as inputs
from scripts import v6_scope_router_tables as packets
from scripts import v6_scope_router_witness as witness


METRICS = {"strict4": 16, "checkerboard": 8, "joint8": 8}


def _fresh_grid(keys, prompts):
    positions = {(k.block, k.history, k.topic, k.cue): i for i, k in enumerate(keys)}
    grid = np.asarray([
        [[[positions[b, h, t, c] for c in scope.TAGS] for t in range(2)] for h in fresh.p48.histories(b, True)]
        for b in range(len(fresh.TOPICS))
    ])
    if grid.shape != (8, 20, 2, 3) or sorted(grid.flat) != list(range(960)):
        raise ValueError("Incomplete fresh checkerboard grid")
    twins = scope.transfer.lookup(prompts)
    if (
        not np.array_equal(twins["fallback"][grid], grid[..., [0, 1, 0]])
        or not np.array_equal(twins["swapped"][grid], grid[..., [1, 0, 0]])
    ):
        raise ValueError("Changed fresh cue controls")
    for block, histories in enumerate(grid):
        for pair in histories:
            a, b = (prompts[i] for i in pair[:, 2])
            left, right = fresh.TOPICS[block]
            if (
                a[:-1] != b[:-1] or a[-1][1].count(left) != 1
                or a[-1][1].replace(left, right) != b[-1][1]
            ):
                raise ValueError("Unequal facts, rules or carriers across the topic contrast")
    return grid


def _copy(prompts, keys):
    canonical = []
    for prompt in prompts:
        first, sep, others = prompt[1][1].partition(". ")
        if not sep or any(c.isdigit() for c in others):
            canonical.append(prompt[:1] + (("user", ""),) + prompt[2:])
        else:
            canonical.append(prompt[:1] + (("user", first + "."),) + prompt[2:])
    return scope._copy(canonical, keys)


def layout(panel):
    if panel == "fresh":
        prompts, keys = fresh.blind(), fresh.key()
        grid = _fresh_grid(keys, prompts)
    elif panel in packets.PAIRED:
        prompts, keys = scope.data.blind(), scope.data.dev_key()
        grid = scope._grid(keys, prompts)
        if panel in inputs.VARIANTS:
            variants = inputs.binding._variants(
                prompts, inputs.binding._topics(prompts), json.loads(inputs.binding.PLAN.read_bytes())["contrast"]
            )
            prompts = variants[0 if panel == "alias" else 1]
    else:
        raise ValueError("Unknown scope scoring panel")
    valid = _copy(prompts, keys)
    targets = np.array([k.permission for k in keys], dtype=np.int8)[grid]
    if not np.array_equal(targets[..., 2], targets[..., 0]):
        raise ValueError("Missing and neutral targets differ")
    if panel == "p48" and not np.array_equal(valid, scope._copy(prompts, keys)):
        raise ValueError("Changed original P48 copy verdicts")
    return grid, targets, valid


def grouped(actions, targets):
    if actions.shape != (8, 20, 2, 2) or targets.shape != actions.shape:
        raise ValueError("Incomplete tagged topic panel")
    core = (actions[:, :16] == targets[:, :16]).reshape(8, 2, 8, 2, 2)
    answer = targets[:, :16].reshape(8, 2, 8, 2, 2)
    conflict = answer[:, 0, :, 0] != answer[:, 0, :, 1]
    if not (conflict.sum(-1) == 1).all() or not np.array_equal(answer[:, 0], answer[:, 1, :, ::-1]):
        raise ValueError("The two assignments must swap the topic answers")
    full = core.all(axis=(3, 4))
    both_topics = core.all(axis=(1, 3))
    return {
        "strict4": full.sum(axis=(1, 2)),
        "checkerboard": (both_topics & conflict).sum(axis=(1, 2)),
        "joint8": full.all(axis=1).sum(axis=1),
    }


def draws():
    return np.random.default_rng(296353).integers(8, size=(10000, 8))


def estimate(counts, samples, control=None):
    paired = control is not None
    result = {}
    for metric, width in METRICS.items():
        x = np.asarray(counts[metric], dtype=np.int64)
        if x.shape != (8,) or x.min() < 0 or x.max() > width:
            raise ValueError("Invalid topic-pair support")
        if paired:
            y = np.asarray(control[metric], dtype=np.int64)
            if y.shape != x.shape or y.min() < 0 or y.max() > width:
                raise ValueError("Invalid paired control")
            x = x - y
        lo, hi = np.percentile(x[samples].mean(1) / width, [2.5, 97.5])
        item = {
            "per_pair": x.tolist(), "width": width, "delta" if paired else "rate": float(x.mean() / width),
            "low": float(lo), "high": float(hi),
        }
        if paired:
            item.update(wins=int((x > 0).sum()), ties=int((x == 0).sum()), losses=int((x < 0).sum()))
        result[metric] = item
    return result


def _one(values, grid, targets, valid):
    actions = (values > 0).astype(np.int8)
    selected = np.where(valid[np.arange(len(actions)), actions], actions, -1)[grid]
    tagged, expected = selected[..., :2], targets[..., :2]
    measured = scope._measure(tagged, expected)
    counts = grouped(tagged, expected)
    for name, by_pair in counts.items():
        if measured[name]["wins"] != by_pair.sum() or measured[name]["n"] != METRICS[name] * 8:
            raise ValueError("Cluster accounting does not match the P48 judge")
    core = expected[:, :16]
    conflicts = core[:, :, 0] != core[:, :, 1]
    correct = tagged[:, :16] == core
    measured["conflict_rows"] = scope._items(correct[np.broadcast_to(conflicts[:, :, None, :], correct.shape)])
    return {
        "oracle": measured,
        "ties": int((values == 0).sum()), "invalid": int((selected < 0).sum()),
        "fallback": {
            "raw_no_tag": scope._items(selected[..., 2] == targets[..., 2]),
            "ingress_neutral": scope._items(selected[..., 0] == targets[..., 2]),
        },
    }, counts


def arm(matrix, axes, samples):
    with np.errstate(over="raise", invalid="raise"):
        mean = matrix.mean(0, dtype=np.float32)
    result, counts = _one(mean, *axes)
    seeds = [_one(row, *axes)[0] for row in matrix]
    result["per_seed"] = {k: [s["oracle"][k]["wins"] for s in seeds] for k in result["oracle"]}
    result["seed_ties"] = [s["ties"] for s in seeds]
    result["intervals"] = estimate(counts, samples)
    return result, counts


def evidence(panel, scores, grid, targets):
    raw = list(packets.raw_rows(packets.read(inputs.WORK / f"{panel}.npz", panel)))
    positions = grid[..., :2].reshape(-1)
    truth = targets[..., :2].reshape(-1).astype(bool)
    selected, _, audit = witness.graph([raw[i] for i in positions], truth.tolist())
    ix = np.asarray(selected)[None, :, None]
    weights = scores["weights"][:, positions]
    values = scores["values"][:, positions]
    support = np.take_along_axis(weights, ix, axis=2)[..., 0]
    oracle = np.take_along_axis(values, ix, axis=2)[..., 0] > 0
    top = weights.argmax(-1)
    output = scores["routed"][:, positions] > 0
    masks = np.broadcast_to((np.arange(20) < 16)[None, :, None, None], (8, 20, 2, 2)).reshape(-1)
    result = {"graph": audit}
    for name, mask in (("core", masks), ("exception", ~masks)):
        result[name] = {
            "n": int(mask.sum()),
            "top_correct": (top[:, mask] == np.asarray(selected)[mask]).sum(1).tolist(),
            "top_ties": ((weights == weights.max(2, keepdims=True)).sum(2)[:, mask] > 1).sum(1).tolist(),
            "mean_mass": support[:, mask].mean(1, dtype=np.float64).tolist(),
            "correct_support_value": (oracle[:, mask] == truth[mask]).sum(1).tolist(),
            "support_correct_output_wrong": (
                (oracle[:, mask] == truth[mask]) & (output[:, mask] != truth[mask])
            ).sum(1).tolist(),
            "support_wrong_output_correct": (
                (oracle[:, mask] != truth[mask]) & (output[:, mask] == truth[mask])
            ).sum(1).tolist(),
        }
    return result


def _decision(arms, contrasts, copy):
    top = arms["routed"]
    oracle = top["oracle"]
    bounds = ("attention", "no_query", "polarity")
    checks = {
        "strict4": min(oracle["strict4"]["wins"], *top["per_seed"]["strict4"]) >= 64,
        "checkerboard": oracle["checkerboard"]["wins"] >= 32,
        "joint8": oracle["joint8"]["wins"] >= 32,
        "exception": oracle["exception"]["rate"] >= 0.875,
        "copy": copy["valid"] == copy["surfaces"],
        "pair_wins": contrasts["p43_attention"]["strict4"]["wins"] >= 6,
        **{
            "above_" + name: contrasts[name]["strict4"]["delta"] > 0
            for name in (*job.p48.ARMS, *job.INTERVENTIONS, *packets.CONTROL)
        },
        **{
            "lower95_" + name: all(contrasts[name][m]["low"] > 0 for m in METRICS)
            for name in bounds
        },
    }
    return {
        "passed": all(checks.values()), "checks": checks,
        "supervision_effect": all(contrasts["outcome"][m]["low"] > 0 for m in METRICS),
    }


def grade(panel, scores, samples):
    axes = layout(panel)
    grid, targets, valid = axes
    arms, counts = {}, {}
    for name, matrix in scores.items():
        if name not in job.TRACE:
            arms[name], counts[name] = arm(matrix, axes, samples)
    controls = {
        "cue_swap": "swapped", "word_swap": "words_swapped",
        "neutral": "ingress_neutral", "no_tag": "raw_no_tag",
    }
    original = scope._report(scores["routed"].mean(0, dtype=np.float32), valid, grid, targets)
    for name, view in controls.items():
        if any(arms[name]["oracle"][k] != v for k, v in original[view].items()):
            raise ValueError("Blind intervention differs from the independent held-grid reindex")
    copy = {"surfaces": int(valid.size), "valid": int(valid.sum())}
    contrasts = {
        k: estimate(counts["routed"], samples, c) for k, c in counts.items() if k != "routed"
    }
    report = {
        "copy": copy, "arms": arms, "routed_minus": contrasts,
        "support_after_seal": evidence(panel, scores, grid, targets),
    }
    if panel in packets.PRIMARY:
        report["gate"] = _decision(arms, contrasts, copy)
    return report


def retention(new, old):
    saved = legacy._frozen()
    results = {"legend": {"attention": "P53 routed", "p48_attention": "P48 attention"}}
    for panel, scorer in (("p43", legacy._p43), ("p44", legacy._p44), ("p45", legacy._p45)):
        scores = old[panel].copy()
        scores["p48_attention"] = scores.pop("attention")
        scores["attention"] = new[panel]["routed"]
        scores.update({k: new[panel][k] for k in job.ARMS if k != "routed"})
        report, gate = scorer(scores, saved[panel])
        results[panel] = report | {"gate": gate}
    return results


def evaluate(panels, old):
    samples = draws()
    result = {name: grade(name, panels[name], samples) for name in packets.PAIRED}
    differences = {}
    for name, original in old["p48"].items():
        current = panels["p48"][name]
        differences[name] = {
            "max_abs": float(np.abs(current - original).max()),
            "seed_action_changes": int(((current > 0) != (original > 0)).sum()),
            "ensemble_action_changes": int(((current.mean(0) > 0) != (original.mean(0) > 0)).sum()),
        }
    result["p48_replay"] = differences
    result["retention"] = retention(panels, old)
    result["gates"] = {
        "transfer": all(result[k]["gate"]["passed"] for k in packets.PRIMARY),
        "support_effect": all(result[k]["gate"]["supervision_effect"] for k in packets.PRIMARY),
        "archived_decisions_match": all(
            not (d["seed_action_changes"] or d["ensemble_action_changes"]) for d in differences.values()
        ),
    }
    return result


def link(panels, p50):
    samples = draws()
    report = {}
    for index, name in enumerate(("p48", "alias", "decoy")):
        axes = layout(name)
        _, full = arm(panels[name]["routed"], axes, samples)
        report[name] = {}
        for j, view in enumerate(inputs.binding.VIEWS):
            entry = {}
            for reader, matrix in p50[f"p{index * 3 + j}"].items():
                _, other = arm(matrix, axes, samples)
                entry[reader] = estimate(full, samples, other)
            report[name][view] = entry
    return report
