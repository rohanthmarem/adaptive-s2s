from __future__ import annotations

import argparse
import os
import time

if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"

import numpy as np

from scripts import v6_contrast_choice_score as previous
from scripts import v6_factor_choice_score as prior
from scripts import v6_local_choice_score as crossing
from scripts import v6_tone_memory_capture as p49
from scripts import v6_tone_memory_score as grade
from scripts import v6_update_choice as model
from scripts import v6_update_choice_capture as capture
from scripts import v6_update_choice_run as run
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once


SCORE = run.PLAN.with_name("update_choice_score.json")
SCOPES = ("licensed", "fixed", "exception")
METRICS = ("scored", "licensed", "fixed", "strict4", "joint8", "exception", "override16")


def _labels(name, audit):
    key, _ = grade._key(name)
    examples = run.inputs.data.panel(name)
    texts = [model.local.parse(row.messages) for row in examples]
    targets = np.stack([key[row.block, row.history, row.side] for row in examples])
    gold = previous._support(texts, targets)
    roles = np.asarray([row.mode for row in examples])
    scored = np.isin(roles, SCOPES)
    if (
        not np.array_equal(scored, (targets >= 0).all(axis=1)) or not np.array_equal(scored, gold >= 0)
        or not np.array_equal(np.diff(audit["offsets"]), [len(s) for s, _ in texts])
        or any(audit["prompt"][x.block, x.history, x.side] != i for i, x in enumerate(examples))
    ):
        raise ValueError("Ambiguous or misaligned postseal support")
    left, right = audit["prompt"].reshape(-1, 2).T
    if any(texts[i][0] != texts[j][0] or texts[i][1] == texts[j][1] for i, j in zip(left, right, strict=True)):
        raise ValueError("Mispaired request contrasts")
    shared = (gold[left] >= 0) & (gold[left] == gold[right])
    if not np.array_equal(shared, roles[left] == "exception") or not np.array_equal(shared, roles[right] == "exception"):
        raise ValueError("P61 support and correction scopes disagree")
    return gold, roles, targets


def _oracle(audit, gold, available):
    labels = np.where(gold >= 0, gold, audit["indices"][:, capture.SELECTORS.index("matched")])
    candidates = audit["candidates"][audit["offsets"][:-1] + np.maximum(0, labels)]
    endpoints = np.where(labels[:, None] >= 0, candidates, 0.0)
    return capture.blend(audit, endpoints, available)


def _audit(audit, gold, roles, targets):
    mask = {name: roles == name for name in SCOPES}
    core = mask["licensed"] | mask["fixed"]
    left, right = audit["prompt"].reshape(-1, 2).T
    offsets = audit["offsets"]

    def by_scope(event):
        return {key: int(np.count_nonzero(event & subset)) for key, subset in mask.items()}

    def pairs_ok(endpoints):
        return (endpoints != 0).all(axis=-1) & ((endpoints > 0) == targets).all(axis=-1) & (gold >= 0)

    def differences(main, other):
        return {"wins": by_scope(main & ~other), "losses": by_scope(other & ~main)}

    gates = {}
    for j, name in enumerate((*model.GATES, "lexical")):
        choices = [model.winner(audit["scores"][i:k, j]) for i, k in zip(offsets[:-1], offsets[1:], strict=True)]
        active = np.asarray([-1 if x is None else x for x in choices])
        gates[name] = {
            "activated": by_scope(active >= 0), "true_support_when_active": by_scope((active >= 0) & (active == gold)),
            "unscored_activation": int(np.count_nonzero((gold < 0) & (active >= 0))),
            "different_across_requests": int(np.count_nonzero(active[left] != active[right])),
        }
    choices = dict(zip(capture.SELECTORS, audit["indices"].T, strict=True))
    endpoints = dict(zip(capture.SELECTORS, audit["endpoints"].transpose(1, 0, 2), strict=True))
    correct = (gold >= 0) & (choices["matched"] == gold)
    primary = pairs_ok(endpoints["matched"])
    selectors = {}
    for arm, indices in choices.items():
        aligned = (gold >= 0) & (indices == gold)
        pair = pairs_ok(endpoints[arm])
        same = (indices[left] >= 0) & (indices[left] == indices[right])
        selectors[arm] = {
            "selected": by_scope(indices >= 0), "correct_support": by_scope(aligned),
            "both_endpoints_ties_fail": by_scope(pair), "support_matched_minus": differences(correct, aligned),
            "endpoints_matched_minus": differences(primary, pair),
            "same_core_history": int(np.count_nonzero(same & core[left])),
            "same_correction_history": int(np.count_nonzero(same & mask["exception"][left])),
        }
    true_pairs = audit["candidates"][offsets[:-1] + np.maximum(0, gold)]
    return {
        "unit": "distinct_text_no_actor_repetition", "texts": by_scope(gold >= 0),
        "unscored": int(np.count_nonzero(gold < 0)), "core_histories": int(core[left].sum()),
        "correction_histories": int(mask["exception"][left].sum()), "gates": gates, "selectors": selectors,
        "true_support_both_endpoints_ties_fail": by_scope(pairs_ok(true_pairs)),
    }


def _paired_actions(name, table):
    key, frames = grade._key(name)

    def events(arm):
        values, ties = grade._play(arm, table[arm], key, frames)
        hit = (values[:1] >= 0) & (values[:1] == key)
        result = {}
        for suffix, rows in (("", hit), ("_ties_fail", hit & ~ties[:1])):
            groups = grade._groups(rows) | prior._overrides(rows)
            result.update({k + suffix: groups[k] for k in METRICS})
        return result

    primary = events("matched")
    comparisons = {}
    for arm in (*capture.SELECTORS[1:], "oracle_support"):
        control = events(arm)
        comparisons[arm] = {
            k: {
                "wins": int(np.count_nonzero(event & ~control[k])),
                "losses": int(np.count_nonzero(control[k] & ~event)),
            }
            for k, event in primary.items()
        }
    return comparisons


def _checks(report, diagnostics):
    delta = report["matched_minus"]
    metrics = report["arms"]["matched"]["metrics"]
    support = diagnostics["selectors"]["p61_matched"]["support_matched_minus"]
    checks = {
        "no_core_support_loss": not (support["losses"]["licensed"] or support["losses"]["fixed"]),
        "improved_correction_support": support["wins"]["exception"] > support["losses"]["exception"],
    }
    for suffix in ("", "_ties_fail"):
        for metric in ("strict4", "joint8", "fixed"):
            field = metric + suffix
            checks["p61_" + field] = delta["p61_matched"][field]["low"] >= 0
        for metric in ("exception", "override16"):
            field = metric + suffix
            checks["p61_" + field] = delta["p61_matched"][field]["low"] > 0
            checks["minimum_" + field] = metrics[field]["rate"] >= 0.875
        for metric in ("strict4", "joint8"):
            field = metric + suffix
            checks["last_" + field] = delta["last_only"][field]["low"] > 0
            checks["shuffle_" + field] = delta["shuffled_gate"][field]["low"] >= 0
        checks["shuffle_exception" + suffix] = delta["shuffled_gate"]["exception" + suffix]["low"] > 0
    return checks


def _gate(name, report, diagnostics):
    inherited = previous._gate(name, report)
    checks = _checks(report, diagnostics)
    return {"p61_gate": inherited, "checks": checks, "passed": inherited["passed"] and all(checks.values())}


def _compare(audit, earlier, diagnosis, published):
    if any(not np.array_equal(audit[k], earlier[k]) for k in ("offsets", "candidates")):
        raise ValueError("Changed P61 common action head")
    for arm, original in (("p61_matched", "matched"), ("p58_matched", "p58")):
        index = capture.SELECTORS.index(arm)
        column = previous.capture.SELECTORS.index(original)
        if (
            not np.array_equal(audit["indices"][:, index], earlier["indices"][:, column])
            or diagnosis["selectors"][arm]["correct_support"] != published["selectors"][original]["correct_support"]
        ):
            raise ValueError("Original selection mismatch")


def _grade():
    seal, panels, audits = run.frozen_predictions()
    pred_sha = sha(run.PRED)
    p61, baseline, old_audits = run.parent.frozen_predictions()
    ref = committed(previous.SCORE)
    p57, earlier = run.stages.frozen_predictions()
    proof, original = p49.read(p49.signature(), committed(p49.PRED)["sha"])
    canonical = committed(grade.SCORE)
    if (
        proof != committed(p49.PRED) or canonical["source"] != grade.signature()
        or ref["predictions"] != sha(run.parent.PRED) or ref["bootstrap"] != grade.BOOT
        or any(seal[k] != p61[k] or seal[k] != p57[k] for k in ("held_bank", "held_coverage", "joins"))
        or any(run.store.fingerprint(baseline[p]["matched"]) != seal["p61_matched"][p] for p in p49.PANELS)
        or p61["arrays"] != seal["p61_replay"]
    ):
        raise ValueError("Different populations or P61 lineage")
    weights = grade._bootstrap()
    reports, evidence, diagnostics, actions = {}, {}, {}, {}
    for name, current in panels.items():
        audit = audits[name]
        gold, roles, targets = _labels(name, audit)
        diagnostics[name] = _audit(audit, gold, roles, targets)
        _compare(audit, old_audits[name], diagnostics[name], ref["audit"][name])
        table = current | {
            "p57_matched": earlier[name]["matched"],
            "oracle_support": _oracle(audit, gold, current["matched"]["available"]),
        }
        report = prior._panel(name, table, original[name], weights, canonical["panels"][name])
        crossing._extend(name, report, table, original[name], weights)
        actions[name] = _paired_actions(name, table)
        evidence[name] = _gate(name, report, diagnostics[name])
        reports[name] = crossing._compact(report)
        for arm in ("p61_matched", "p58_matched", "p57_matched"):
            reference = "matched" if arm == "p61_matched" else arm
            if reports[name]["arms"][arm] != ref["panels"][name]["arms"][reference]:
                raise ValueError("P61, P58 or P57 benchmark drift")
    if run.signature() != seal["source"] or sha(run.PRED) != pred_sha or sha(run.FIT) != seal["fit"]:
        raise ValueError("Changed P68 dependencies while scoring")
    plan = committed(run.PLAN)
    return {
        "study": "P68", "predictions": pred_sha, "fit": seal["fit"], "source": seal["source"],
        "actors": grade.ACTORS, "coverage": grade._coverage(seal["held_coverage"], original["p45"]),
        "bootstrap": grade.BOOT, "p49_seeds_averaged": list(grade.fit.SEEDS),
        "measurement": plan["evaluation"], "panels": reports, "audit": diagnostics,
        "paired_actions": actions, "evidence": {**evidence, "passed": all(v["passed"] for v in evidence.values())},
        "promotion": False, "limitations": [*ref["limitations"], *plan["evaluation"]["limits"]],
    }


def frozen():
    result = committed(SCORE)
    cost = result.pop("grading")
    run.stages._validate_cost(cost)
    if _grade() != result:
        raise ValueError("P68 score changed")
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
    print("P68", digest(SCORE), "evidence", result["evidence"]["passed"], "promotion", False)


if __name__ == "__main__":
    main()
