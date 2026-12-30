from __future__ import annotations

import argparse
import os
import time

if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

from scripts import v6_factor_choice_capture as capture
from scripts import v6_factor_choice_run as run
from scripts import v6_tone_memory_capture as p49
from scripts import v6_tone_memory_score as grade
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once


SCORE = run.PLAN.with_name("factor_choice_score.json")
PARENTS = ("absolute", "hard", "shuffled", "off")
CONTROLS = (*run.SPEC["mixture"]["negative_controls"], "p49_absolute", "p49_hard")
FAILURE_METRICS = ("strict4", "joint8", "reversal4", "fixed", "exception", "override8", "override16")


def _overrides(hit):
    forced = hit[..., 16:20, :, :].reshape(*hit.shape[:-3], 2, 2, 2, 2)
    pairs = forced.all(axis=(-3, -2, -1))
    return {"override8": pairs, "override16": pairs.all(axis=-1)}


def _measure(values, ties, targets, reference=None):
    report, units = grade._measure(values, ties, targets)
    if reference is not None and any(v != reference[k] for k, v in report.items()):
        raise ValueError("P49 denominator, action or rendering parity failed")
    hit = (values >= 0) & (values == targets)
    for key, event in _overrides(hit).items():
        report["metrics"][key] = grade._summary(event)
        units[key] = grade._counts(event)[0]
    strict = hit & ~ties
    groups = grade._groups(strict) | _overrides(strict)
    for name in FAILURE_METRICS:
        key = f"{name}_ties_fail"
        report["metrics"][key] = grade._summary(groups[name])
        units[key] = grade._counts(groups[name])[0]
    return report, units


def _arms(table, original):
    for key, parent in (("matched", "absolute"), ("hard_cue", "hard")):
        if not np.array_equal(table[key]["available"], original[parent]["available"]):
            raise ValueError("P49 recording alignment changed")
    neutral = table["always_neutral"]["margins"]
    sad = table["always_sad"]["margins"]
    oracle = np.stack((neutral[..., 0], sad[..., 1]), axis=-1)
    return {
        **table,
        "oracle_cue": {"margins": oracle, "available": table["matched"]["available"]},
        "neutral_rule": table["matched"],
        **{f"p49_{k}": original[k] for k in PARENTS},
    }


def _panel(name, table, original, weights, canonical):
    targets, frames = grade._key(name)
    arms, units = {}, {}
    for arm, item in _arms(table, original).items():
        values, ties = grade._play(arm, item, targets, frames)
        if not arm.startswith("p49_"):
            values, ties = values[:1], ties[:1]
        parent = arm.removeprefix("p49_") if arm.startswith("p49_") or arm == "neutral_rule" else None
        reference = canonical["arms"][parent] if parent is not None else None
        arms[arm], units[arm] = _measure(values, ties, targets, reference)
    denominators = {key: value["n"] for key, value in arms["matched"]["metrics"].items()}
    expected = grade.CFG["p45_max_groups"] | {"override8": 36, "override16": 18}
    if any(denominators[k] != n * p49.PANELS[name] for k, n in expected.items()):
        raise ValueError("Required counterfactual group missing")
    comparisons = {}
    for arm, counts in units.items():
        arms[arm]["actor_intervals"] = grade._intervals(weights, counts, denominators)
        if arm != "matched":
            paired = {k: units["matched"][k] - counts[k] for k in denominators}
            comparisons[arm] = grade._intervals(weights, paired, denominators)
    rendering = {
        "prompts": targets.size // 2, "both_valid": int(frames.all(axis=-1).sum()),
        "surfaces": frames.size, "valid": int(frames.sum()),
    }
    if rendering != canonical["copy_both_frames"]:
        raise ValueError("Changed P49 frame validity")
    return {
        "blocks": p49.PANELS[name], "copy_both_frames": rendering,
        "arms": arms, "matched_minus": comparisons,
    }


def _gate(primary):
    metrics = primary["arms"]["matched"]["metrics"]
    tests = {}
    for name, suffix in (("original", ""), ("ties_fail", "_ties_fail")):
        positive = {
            arm: primary["matched_minus"][arm]["strict4" + suffix]["low"] > 0 for arm in CONTROLS
        }
        criteria = {
            "strict4_lower95_positive_against_all": all(positive.values()),
            "joint8_nonzero": metrics["joint8" + suffix]["hits"] > 0,
            "reversal4_nonzero": metrics["reversal4" + suffix]["hits"] > 0,
            "fixed_at_least_0.875": metrics["fixed" + suffix]["rate"] >= 0.875,
            "exception_at_least_0.875": metrics["exception" + suffix]["rate"] >= 0.875,
        }
        tests[name] = {"strict4_by_control": positive, "criteria": criteria, "passed": all(criteria.values())}
    return {"panel": "p45", **tests, "passed": all(row["passed"] for row in tests.values())}


def _grade():
    seal, panels = run.frozen_predictions()
    pred_sha = sha(run.PRED)
    parent = committed(p49.PRED)
    proof, original = p49.read(p49.signature(), parent["sha"])
    canonical = committed(grade.SCORE)
    if proof != parent or canonical["source"] != grade.signature():
        raise ValueError("Changed P49 prediction lineage")
    coverage = grade._coverage(seal["held_coverage"], original["p45"])
    weights = grade._bootstrap()
    reports = {
        p: _panel(p, panels[p], original[p], weights, canonical["panels"][p]) for p in p49.PANELS
    }
    if run.signature() != seal["source"] or sha(run.PRED) != pred_sha or sha(run.FIT) != seal["fit"]:
        raise ValueError("Capture changed during grading")
    return {
        "study": "P57", "predictions": pred_sha, "fit": seal["fit"], "source": seal["source"],
        "actors": grade.ACTORS, "coverage": coverage, "bootstrap": grade.BOOT,
        "p49_seeds": list(grade.fit.SEEDS), "per_seed": "P49_only_others_deterministic",
        "measurement": run.SPEC["measurement"], "panels": reports,
        "evidence": _gate(reports["p45"]), "promotion": False,
        "limitations": [*grade.SPEC["limitations"], "both_panels_previously_scored_by_P49"],
    }


def frozen():
    result = committed(SCORE)
    cost = result.pop("grading")
    run._validate_cost(cost)
    if _grade() != result:
        raise ValueError("Changed P57 grade")
    return result | {"grading": cost}


def main(argv=None):
    cli = argparse.ArgumentParser()
    stage = cli.add_mutually_exclusive_group(required=True)
    stage.add_argument("--score", action="store_true")
    stage.add_argument("--verify", action="store_true")
    args = cli.parse_args(argv)
    if args.score:
        run._new(SCORE)
        start = time.perf_counter()
        result = _grade()
        result["grading"] = run._cost(start)
        write_once(SCORE, result)
    else:
        result = frozen()
    print("P57", digest(SCORE), "evidence", result["evidence"]["passed"], "promotion", False)


if __name__ == "__main__":
    main()
