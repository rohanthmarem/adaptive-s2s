from __future__ import annotations

import argparse
import os
import time

if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"

import numpy as np

from scripts import v6_factor_choice_score as prior
from scripts import v6_local_choice_run as run
from scripts import v6_tone_memory_capture as p49
from scripts import v6_tone_memory_score as grade
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once


SCORE = run.PLAN.with_name("local_choice_score.json")


def _crossings(hit):
    groups = grade._groups(hit)["strict4"]
    core = groups.reshape(*groups.shape[:-1], 2, 2, 2, 2)
    return {
        "order8": core.all(axis=-1),
        "order16": core.all(axis=(-4, -1)),
        "polarity8": core.all(axis=-3),
    }


def _extend(name, report, table, original, weights):
    key, frames = grade._key(name)
    counts = {}
    for arm, item in prior._arms(table, original).items():
        values, ties = grade._play(arm, item, key, frames)
        if not arm.startswith("p49_"):
            values, ties = values[:1], ties[:1]
        hit = (values >= 0) & (values == key)
        counts[arm] = {}
        for suffix, rows in (("", hit), ("_ties_fail", hit & ~ties)):
            for metric, event in _crossings(rows).items():
                field = metric + suffix
                report["arms"][arm]["metrics"][field] = grade._summary(event)
                counts[arm][field] = grade._counts(event)[0]
    expected = {"order8": 8, "order16": 4, "polarity8": 8}
    n = {k + suffix: v * grade.ACTORS * p49.PANELS[name] for k, v in expected.items() for suffix in ("", "_ties_fail")}
    for arm, units in counts.items():
        if any(report["arms"][arm]["metrics"][k]["n"] != v for k, v in n.items()):
            raise ValueError("A history crossing is incomplete")
        report["arms"][arm]["actor_intervals"].update(grade._intervals(weights, units, n))
        if arm != "matched":
            delta = {k: counts["matched"][k] - units[k] for k in n}
            report["matched_minus"][arm].update(grade._intervals(weights, delta, n))


def _gate(primary):
    inherited = prior._gate(primary)
    comparisons = primary["matched_minus"]["p57_matched"]
    tests = {k: comparisons[k]["low"] > 0 for k in ("strict4", "strict4_ties_fail")}
    return {
        "p57_gate": inherited, "lower95_positive_vs_p57": tests,
        "passed": inherited["passed"] and all(tests.values()),
    }


def _compact(report):
    arms = report["arms"]
    n = {k: m["n"] for k, m in arms["matched"]["metrics"].items()}
    for arm, result in arms.items():
        if {k: m["n"] for k, m in result["metrics"].items()} != n:
            raise ValueError("Arm-specific denominators")
        arms[arm] = {
            "hits": {k: m["hits"] for k, m in result["metrics"].items()},
            "available": result["availability"]["hits"], "ties": result["ties"]["hits"],
            "invalid": result["invalid_frame"]["hits"], "complete_pairs": result["complete_pairs"],
            "actor_intervals": {k: [v["low"], v["high"]] for k, v in result["actor_intervals"].items()},
        }
    report["denominators"] = n
    report["matched_minus"] = {
        arm: {k: [v["low"], v["high"]] for k, v in fields.items()}
        for arm, fields in report["matched_minus"].items()
    }
    return report


def _grade():
    seal, panels = run.frozen_predictions()
    pred_sha = sha(run.PRED)
    parent, earlier = run.parent.frozen_predictions()
    pinned = committed(prior.SCORE)
    proof, original = p49.read(p49.signature(), committed(p49.PRED)["sha"])
    canonical = committed(grade.SCORE)
    if (
        proof != committed(p49.PRED) or canonical["source"] != grade.signature()
        or pinned["predictions"] != sha(run.parent.PRED)
        or any(seal[k] != parent[k] for k in ("held_bank", "held_coverage", "joins"))
    ):
        raise ValueError("Different P49 or P57 lineage")
    coverage = grade._coverage(seal["held_coverage"], original["p45"])
    weights = grade._bootstrap()
    reports = {}
    for name, current in panels.items():
        table = current | {"p57_matched": earlier[name]["matched"]}
        report = prior._panel(name, table, original[name], weights, canonical["panels"][name])
        if report["arms"]["p57_matched"] != pinned["panels"][name]["arms"]["matched"]:
            raise ValueError("P57 action or uncertainty drift")
        _extend(name, report, table, original[name], weights)
        reports[name] = report
    if run.signature() != seal["source"] or sha(run.PRED) != pred_sha or sha(run.FIT) != seal["fit"]:
        raise ValueError("Changed P58 capture during grading")
    evidence = _gate(reports["p45"])
    return {
        "study": "P58", "predictions": pred_sha, "fit": seal["fit"], "source": seal["source"],
        "actors": grade.ACTORS, "coverage": coverage, "bootstrap": grade.BOOT,
        "p49_seeds_averaged": list(grade.fit.SEEDS), "measurement": committed(run.PLAN)["evaluation"],
        "panels": {name: _compact(report) for name, report in reports.items()},
        "evidence": evidence, "promotion": False,
        "limitations": [*grade.SPEC["limitations"], "P49_P57_panel_reuse", "no_fresh_speaker_claim"],
    }


def frozen():
    result = committed(SCORE)
    cost = result.pop("grading")
    run.parent._validate_cost(cost)
    if _grade() != result:
        raise ValueError("Changed P58 score")
    return result | {"grading": cost}


def main(argv=None):
    cli = argparse.ArgumentParser()
    stage = cli.add_mutually_exclusive_group(required=True)
    stage.add_argument("--score", action="store_true")
    stage.add_argument("--verify", action="store_true")
    if cli.parse_args(argv).score:
        run.parent._new(SCORE)
        start = time.perf_counter()
        result = _grade()
        result["grading"] = run.parent._cost(start)
        write_once(SCORE, result)
    else:
        result = frozen()
    print("P58", digest(SCORE), "evidence", result["evidence"]["passed"], "promotion", False)


if __name__ == "__main__":
    main()
