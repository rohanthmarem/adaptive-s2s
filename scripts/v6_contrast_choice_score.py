from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict

if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"

import numpy as np

from scripts import v6_contrast_choice_capture as capture
from scripts import v6_contrast_choice_run as run
from scripts import v6_factor_choice_score as prior
from scripts import v6_local_choice_score as previous
from scripts import v6_tone_memory_capture as p49
from scripts import v6_tone_memory_score as grade
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once


SCORE = run.PLAN.with_name("contrast_choice_score.json")


def _support(texts, targets):
    def remove(sentences, request, i):
        return request, sentences[:i], sentences[i + 1:]

    index = defaultdict(set)
    for (sentences, request), target in zip(texts, targets, strict=True):
        if min(target) >= 0:
            for i, s in enumerate(sentences):
                index[remove(sentences, request, i), tuple(target)].add(s)
    labels = np.full(len(texts), -1, np.int64)
    for row, ((sentences, request), target) in enumerate(zip(texts, targets, strict=True)):
        if min(target) >= 0:
            changed = [
                i for i, s in enumerate(sentences)
                if index.get((remove(sentences, request, i), tuple(1 - target)), set()) - {s}
            ]
            if len(changed) == 1:
                labels[row] = changed[0]
    return labels


def _audit(name, audit):
    key, _ = grade._key(name)
    examples = run.inputs.data.panel(name)
    texts = [run.model.local.parse(row.messages) for row in examples]
    targets = np.stack([key[row.block, row.history, row.side] for row in examples])
    gold = _support(texts, targets)
    offsets, indices, pairs = (audit[k] for k in capture.AUDIT)
    lengths = np.diff(offsets)
    if not np.array_equal(lengths, [len(s) for s, _ in texts]):
        raise ValueError("Different sentence boundaries")
    roles = np.array([row.mode for row in examples])
    masks = {k: roles == k for k in ("licensed", "fixed", "exception")}
    core = masks["licensed"] | masks["fixed"]
    scored = core | masks["exception"]
    if not np.array_equal(scored, (targets >= 0).all(axis=1)):
        raise ValueError("Unexpected scoring mask")
    histories = defaultdict(list)
    for i, (sentences, _) in enumerate(texts):
        if core[i]:
            histories[sentences].append(i)
    if any(len(positions) != 2 or len({roles[j] for j in positions}) != 2 for positions in histories.values()):
        raise ValueError("Unpaired core history")
    left, right = np.asarray(list(histories.values())).T

    def by_scope(valid):
        return {k: int(np.count_nonzero(valid & mask)) for k, mask in masks.items()}

    def correct(choice):
        values = pairs[offsets[:-1] + np.maximum(0, choice)]
        return (choice >= 0) & (values != 0).all(axis=1) & ((values > 0) == targets).all(axis=1)

    result = {}
    for label, choice in zip(capture.SELECTORS, indices.T, strict=True):
        agrees = (choice[left] >= 0) & (choice[left] == choice[right])
        result[label] = {
            "selected": by_scope(choice >= 0), "correct_support": by_scope((gold >= 0) & (choice == gold)),
            "same_sentence_core_histories": int(agrees.sum()),
            "last_sentence_core_texts": int(((choice == lengths - 1) & core).sum()),
            "both_selected_common_head_ties_fail": by_scope(correct(choice)),
        }
    return {
        "unit": "distinct_prompt_no_actor_repetition", "core_histories": len(left),
        "texts": by_scope(scored), "identified": by_scope(gold >= 0),
        "both_true_support_common_head_ties_fail": by_scope(correct(gold)), "selectors": result,
    }


def _gate(name, report):
    inherited = previous._gate(report)
    inherited["p57_gate"]["panel"] = name
    metrics = report["arms"]["matched"]["metrics"]
    deltas = report["matched_minus"]
    lower = 0.0 if name == "p45" else -0.05
    gains = ("strict4", "joint8") if name == "p45" else ("strict4", "joint8", "fixed", "exception")
    checks = {}
    for suffix in ("", "_ties_fail"):
        for arm in ("no_request", "no_retrieval"):
            checks[arm + "_strict4" + suffix] = deltas[arm]["strict4" + suffix]["low"] > 0
        for metric in gains:
            low = deltas["p58_matched"][metric + suffix]["low"]
            checks["p58_" + metric + suffix] = low > lower if name == "p45" else low >= lower
        for metric in ("order8", "polarity8", "override16"):
            checks["nonzero_" + metric + suffix] = metrics[metric + suffix]["hits"] > 0
    return {
        "p58_gate": inherited, "p58_delta_floor": lower, "checks": checks,
        "passed": inherited["passed"] and all(checks.values()),
    }


def _grade():
    seal, panels, audits = run.frozen_predictions()
    pred_sha = sha(run.PRED)
    p58, local = run.previous.frozen_predictions()
    p57, earlier = run.stages.frozen_predictions()
    proof, original = p49.read(p49.signature(), committed(p49.PRED)["sha"])
    canonical = committed(grade.SCORE)
    ref58, ref57 = committed(previous.SCORE), committed(prior.SCORE)
    if (
        proof != committed(p49.PRED) or canonical["source"] != grade.signature()
        or ref58["predictions"] != sha(run.previous.PRED) or ref57["predictions"] != sha(run.stages.PRED)
        or any(seal[k] != p58[k] or seal[k] != p57[k] for k in ("held_bank", "held_coverage", "joins"))
        or any(run.store.fingerprint(local[p]["matched"]) != seal["p58_replay"][p] for p in p49.PANELS)
    ):
        raise ValueError("Changed parent populations, lineage or P58 replay")
    weights = grade._bootstrap()
    reports, evidence, diagnostics = {}, {}, {}
    for name, current in panels.items():
        table = current | {"p57_matched": earlier[name]["matched"]}
        report = prior._panel(name, table, original[name], weights, canonical["panels"][name])
        if report["arms"]["p57_matched"] != ref57["panels"][name]["arms"]["matched"]:
            raise ValueError("Different P57 result")
        previous._extend(name, report, table, original[name], weights)
        evidence[name] = _gate(name, report)
        reports[name] = previous._compact(report)
        if reports[name]["arms"]["p58_matched"] != ref58["panels"][name]["arms"]["matched"]:
            raise ValueError("Different P58 result")
        diagnostics[name] = _audit(name, audits[name])
    if run.signature() != seal["source"] or sha(run.PRED) != pred_sha or sha(run.FIT) != seal["fit"]:
        raise ValueError("P61 dependencies changed while grading")
    return {
        "study": "P61", "predictions": pred_sha, "fit": seal["fit"], "source": seal["source"],
        "actors": grade.ACTORS, "coverage": grade._coverage(seal["held_coverage"], original["p45"]),
        "bootstrap": grade.BOOT, "p49_seeds_averaged": list(grade.fit.SEEDS),
        "measurement": committed(run.PLAN)["evaluation"], "panels": reports, "audit": diagnostics,
        "evidence": {**evidence, "passed": all(v["passed"] for v in evidence.values())},
        "promotion": False, "limitations": [*ref58["limitations"], "P58_outcomes_informed_P61_design"],
    }


def frozen():
    result = committed(SCORE)
    cost = result.pop("grading")
    run.stages._validate_cost(cost)
    if _grade() != result:
        raise ValueError("Changed P61 score")
    return result | {"grading": cost}


def main(argv=None):
    cli = argparse.ArgumentParser()
    stage = cli.add_mutually_exclusive_group(required=True)
    stage.add_argument("--score", action="store_true")
    stage.add_argument("--verify", action="store_true")
    if cli.parse_args(argv).score:
        run.stages._new(SCORE)
        start = time.perf_counter()
        result = _grade()
        result["grading"] = run.stages._cost(start)
        write_once(SCORE, result)
    else:
        result = frozen()
    print("P61", digest(SCORE), "evidence", result["evidence"]["passed"], "promotion", False)


if __name__ == "__main__":
    main()
