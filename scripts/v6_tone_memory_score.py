from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

if __name__ == "__main__":
    for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[env] = "1"

import numpy as np

from scripts import v6_tone_memory_capture as capture
from scripts import v6_tone_memory_data as data
from scripts import v6_tone_memory_fit as fit
from scripts import v6_tone_memory_inputs as inputs
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once


SCORE = inputs.PLAN.with_name("tone_memory_score.json")
SPEC = json.loads(inputs.PLAN.read_bytes())
CFG = SPEC["measurement"]
BOOT = CFG["uncertainty"]
ACTORS = SPEC["population"]["cremad"]["actors"]
CONTROLS = ("constant", "hard", "shuffled", "exchange", "neutral", "off", "words_swapped")
LICENSE, NEUTRAL, FIXED, _ = np.asarray(data.CORE).T
ROWS = np.arange(len(data.CORE))
MISSING = -1
INVALID = -2


def _key(panel):
    from scripts import v6_licensed_choice as original

    blocks = capture.PANELS[panel]
    shape = (blocks, data.NO_RULE + 1, 2)
    seen = np.zeros(shape, bool)
    frames = np.zeros((*shape, 2), bool)
    targets = np.full((*shape, 2), MISSING, np.int8)
    facts = (
        [original.FACT] if panel == "p45"
        else [style.fact for style in data.NOVEL_STYLES for _ in data.NOVEL_TOPICS]
    )
    for row in data.panel(panel):
        index = row.block, row.history, row.side
        if seen[index] or row.script != data.HELD[row.side]:
            raise ValueError("Duplicate or misaligned prompt")
        seen[index] = True
        fact = facts[row.block]
        for action in (False, True):
            canonical = f"Would you like to {fact}?" if action else f"Go ahead and {fact}."
            try:
                frames[(*index, int(action))] = data.reply(row.messages, action) == canonical
            except ValueError:
                frames[(*index, int(action))] = False
        for v, voice in enumerate(data.VOICES):
            answer = row.permission(voice)
            if row.history == data.NO_RULE:
                if answer is not None:
                    raise ValueError("No-rule prompts cannot have a target")
            elif type(answer) is bool:
                targets[(*index, v)] = answer
            else:
                raise ValueError("Missing action label")
    if (
        not seen.all()
        or not np.all(targets[:, ROWS, LICENSE] == (NEUTRAL[:, None] ^ np.arange(2)))
        or not np.all(targets[:, ROWS, 1 - LICENSE] == FIXED[:, None])
        or not np.all(targets[:, len(ROWS):-1] == np.asarray(data.EXCEPTIONS)[:, 1, None, None])
    ):
        raise ValueError("Incomplete or inconsistent P49 labels")
    return targets, frames


def _play(arm, item, targets, frames):
    available = item["available"]
    if arm == "neutral_rule":
        available = available & (targets >= 0)
        action = np.broadcast_to(targets[..., :1] == 1, (1, *available.shape))
        ties = np.zeros_like(action)
    else:
        margins = item["margins"]
        with np.errstate(invalid="raise", over="raise"):
            mean = margins.mean(axis=0, dtype=np.float32, keepdims=True)
        runs = np.concatenate((mean, margins))
        action = runs > 0
        ties = (runs == 0) & available
    if arm == "words_swapped":
        frames = frames[:, :, ::-1]
    rendered = np.where(action, frames[..., 1, None], frames[..., 0, None])
    return np.where(available, np.where(rendered, action.astype(np.int8), INVALID), MISSING), ties


def _roles(rows):
    return {
        "licensed": rows[..., ROWS, LICENSE, :],
        "fixed": rows[..., ROWS, 1 - LICENSE, :],
        "exception": rows[..., len(ROWS):-1, :, :],
        "no_rule": rows[..., -1, :, :],
    }


def _groups(hit):
    roles = _roles(hit)
    active, other = roles["licensed"], roles["fixed"]
    both = active & other
    assignments = both.reshape(*both.shape[:-2], 2, 8, 2).all(axis=-3)
    conflict = 1 ^ NEUTRAL[:8] ^ FIXED[:8]
    reversal = active.all(axis=-1).reshape(*active.shape[:-2], 2, 2, 4)
    return {
        "scored": hit[..., :data.NO_RULE, :, :],
        "core": hit[..., :len(ROWS), :, :],
        "licensed": active,
        "fixed": other,
        "exception": roles["exception"],
        "strict4": both.all(axis=-1),
        "joint8": assignments.all(axis=-1),
        "checkerboard": assignments[..., np.arange(8), conflict],
        "agreement": assignments[..., np.arange(8), 1 - conflict],
        "reversal4": reversal.all(axis=-2),
        "exception4": roles["exception"].all(axis=(-2, -1)),
    }


def _counts(events):
    return events.reshape(*events.shape[:2], -1).sum(axis=-1, dtype=np.int64)


def _summary(events):
    totals = _counts(events).sum(axis=1).tolist()
    n = events[0].size
    return {"n": n, "hits": totals[0], "rate": totals[0] / n, "per_seed": totals[1:]}


def _slices(hit, targets):
    h, s, v = np.indices(targets.shape[1:])
    core = h < len(ROWS)
    active = np.zeros_like(core)
    active[ROWS, LICENSE] = True
    masks = {
        "scored": h < data.NO_RULE, "licensed": active, "fixed": core & ~active,
        "exception": ~core & (h < data.NO_RULE),
    }
    return {
        name: {kind: _summary(hit[..., mask & (axis == i)]) for kind, mask in masks.items()}
        for axis, labels in ((s, data.HELD), (v, data.VOICES))
        for i, name in enumerate(labels)
    }


def _measure(played, ties, targets):
    hit = (played >= 0) & (played == targets)
    groups = _groups(hit)
    sensitivity = {}
    for name, pairs in _roles(played).items():
        complete = (pairs >= 0).all(axis=-1)
        flips = complete & (pairs[..., 0] != pairs[..., 1])
        groups[f"{name}_flip"] = flips
        valid = _counts(complete).sum(axis=1).tolist()
        changed = _counts(flips).sum(axis=1).tolist()
        sensitivity[name] = {
            "pairs": complete[0].size,
            "incomplete": complete[0].size - valid[0],
            "complete": valid[0], "flips": changed[0],
            "conditional_rate": changed[0] / valid[0] if valid[0] else None,
            "per_seed_incomplete": [complete[0].size - n for n in valid[1:]],
            "per_seed_conditional_rate": [f / n if n else None for f, n in zip(changed[1:], valid[1:], strict=True)],
        }
    clips = played[0, :, 0, 0] != MISSING
    report = {
        "metrics": {k: _summary(v) for k, v in groups.items()},
        "sensitivity": sensitivity,
        "by_script_and_voice": _slices(hit, targets),
        "availability": _summary(played != MISSING),
        "invalid_frame": _summary(played == INVALID),
        "ties": _summary(ties),
        "unique_actors": int(clips.any(axis=(1, 2)).sum()),
        "unique_clips": int(clips.sum()),
        "complete_pairs": int(clips.all(axis=-1).sum()),
    }
    return report, {name: _counts(v)[0] for name, v in groups.items()}


def _bootstrap():
    rng = np.random.Generator(np.random.PCG64(BOOT["seed"]))
    indices = rng.integers(ACTORS, size=(BOOT["draws"], ACTORS))
    weights = np.zeros_like(indices)
    np.add.at(weights, (np.arange(len(weights))[:, None], indices), 1)
    return weights


def _intervals(weights, counts, denominators):
    columns = np.stack([counts[k] for k in denominators], axis=1)
    n = np.asarray(list(denominators.values()))
    if columns.shape != (ACTORS, len(n)) or (n <= 0).any() or (n % ACTORS).any():
        raise ValueError("Expected all actors with common trial counts")
    totals = columns.sum(axis=0)
    draws = weights @ columns
    limits = np.quantile(draws / n, BOOT["interval"], axis=0, method="linear")
    return {
        k: {"estimate": float(totals[j] / n[j]), "low": float(limits[0, j]), "high": float(limits[1, j])}
        for j, k in enumerate(denominators)
    }


def _panel(name, table, weights):
    targets, frames = _key(name)
    arms, units = {}, {}
    for arm in (*capture.ARMS, "neutral_rule"):
        item = table["absolute" if arm == "neutral_rule" else arm]
        values, ties = _play(arm, item, targets, frames)
        arms[arm], units[arm] = _measure(values, ties, targets)
    denominators = {k: v["n"] for k, v in arms["absolute"]["metrics"].items()}
    if any(denominators[k] != n * capture.PANELS[name] for k, n in CFG["p45_max_groups"].items()):
        raise ValueError("A required group was dropped")
    for k, counts in units.items():
        arms[k]["actor_intervals"] = _intervals(weights, counts, denominators)
    deltas = {}
    for k in CONTROLS:
        differences = {m: units["absolute"][m] - units[k][m] for m in denominators}
        deltas[k] = _intervals(weights, differences, denominators)
    return {
        "blocks": capture.PANELS[name],
        "copy_both_frames": {
            "prompts": targets.size // 2, "both_valid": int(frames.all(axis=-1).sum()),
            "surfaces": frames.size, "valid": int(frames.sum()),
        },
        "arms": arms,
        "absolute_minus": deltas,
    }


def _gate(primary):
    scores = primary["arms"]["absolute"]["metrics"]
    positive = {k: primary["absolute_minus"][k]["strict4"]["low"] > 0 for k in CONTROLS}
    tests = {
        "strict4_lower95_positive_against_all": all(positive.values()),
        "joint8_nonzero": scores["joint8"]["hits"] > 0,
        "reversal4_nonzero": scores["reversal4"]["hits"] > 0,
        "fixed_at_least_0.875": scores["fixed"]["rate"] >= 0.875,
        "exception_at_least_0.875": scores["exception"]["rate"] >= 0.875,
    }
    return {"panel": "p45", "strict4_by_control": positive, "criteria": tests, "passed": all(tests.values())}


def evaluate(grids):
    capture.validate(grids, ACTORS)
    weights = _bootstrap()
    panels = {k: _panel(k, grids[k], weights) for k in capture.PANELS}
    return {
        "study": "P49", "actors": ACTORS, "seeds": list(fit.SEEDS),
        "action": CFG["action"], "per_seed": "hits_in_registered_seed_order_empty_for_neutral_rule",
        "missing": CFG["missing"], "neutral_rule": "NEU_policy_on_present_pairs_undefined_without_rule",
        "flips": "all_slots_with_complete_pair_conditionals_separate",
        "bootstrap": BOOT, "panels": panels, "evidence": _gate(panels["p45"]),
        "limitations": SPEC["limitations"], "promotion": False,
    }


def signature():
    comparators = "_".join(CONTROLS[:-1]) + "_and_" + CONTROLS[-1]
    if (
        committed(inputs.PLAN) != SPEC or SPEC["promotion"]
        or CFG["primary_panel"] != "p45" or CFG["primary"] != "strict4"
        or CFG["comparison"] != f"paired_absolute_minus_{comparators}_per_metric_no_control_selection"
    ):
        raise ValueError("Unregistered P49 measurement")
    return {
        "plan": sha(inputs.PLAN), "protocol": sha(fit.PLAN), "fit": sha(fit.FIT),
        "predictions": sha(capture.PRED), "grader": sha(Path("scripts/v6_tone_memory_score.py")),
    }


def _coverage(registered, table):
    counts = (
        "actors", "actors_with_probes", "expected_probes", "probes", "missing_probe_clips",
        "unpaired_probe_clips", "prefix_pairs", "missing_prefix_clips", "complete_prefix_actors",
        "complete_ticks", "hard_abstentions",
    )
    observed = table["absolute"]["available"][:, 0, 0]
    hard = table["hard"]["available"][:, 0, 0]
    pairs = {s: int(observed[:, i, :].all(axis=-1).sum()) for i, s in enumerate(data.HELD)}
    if (
        any(type(registered[k]) is not int or registered[k] < 0 for k in counts)
        or registered["actors"] != ACTORS or registered["expected_probes"] != observed.size
        or registered["actors_with_probes"] != int(observed.any(axis=(1, 2)).sum())
        or registered["probes"] != int(observed.sum()) or registered["pairs_by_script"] != pairs
        or registered["hard_abstentions"] != int((observed & ~hard).sum())
        or registered["unpaired_probe_clips"] + registered["missing_probe_clips"] != int((~observed).sum())
    ):
        raise ValueError("Inconsistent sealed recording counts")
    return {k: registered[k] for k in counts} | {"pairs_by_script": pairs}


def _grade():
    source = signature()
    grids = capture.frozen()
    predictions = committed(capture.PRED)
    coverage = _coverage(predictions["held_coverage"], grids["p45"])
    report = evaluate(grids)
    jobs = committed(fit.FIT)["jobs"]
    costs = [job for runs in jobs.values() for job in runs]
    if signature() != source:
        raise ValueError("Capture changed during grading")
    return {
        "source": source, "coverage": coverage,
        "training": {
            "jobs": len(costs), "seconds": sum(j["seconds"] for j in costs),
            "process_peak_rss_bytes": max(j["process_peak_rss_bytes"] for j in costs),
        },
        "replay": {k: predictions[k] for k in ("seconds", "process_peak_rss_bytes")},
        **report,
    }


def frozen():
    saved = committed(SCORE)
    cost = saved.pop("grading")
    if (
        set(cost) != {"seconds", "process_peak_rss_bytes"} or not 0 < cost["seconds"] < math.inf
        or type(cost["process_peak_rss_bytes"]) is not int or cost["process_peak_rss_bytes"] <= 0
        or _grade() != saved
    ):
        raise ValueError("Changed P49 score or provenance")
    return saved | {"grading": cost}


def main(argv=None):
    cli = argparse.ArgumentParser()
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--score", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = cli.parse_args(argv)
    if SCORE.is_symlink():
        raise ValueError("Redirected grade")
    if args.score:
        if SCORE.exists():
            raise FileExistsError("P49 already graded")
        start = time.perf_counter()
        result = _grade()
        result["grading"] = {"seconds": time.perf_counter() - start, "process_peak_rss_bytes": fit.rss()}
        write_once(SCORE, result)
    else:
        result = frozen()
    print("P49", digest(SCORE), "evidence", result["evidence"]["passed"], "promotion", False)


if __name__ == "__main__":
    main()
