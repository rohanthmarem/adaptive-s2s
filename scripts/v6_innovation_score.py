import argparse
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np

from scripts import run_v6_innovation as job
from scripts import v6_innovation_bank as bank
from scripts import v6_innovation_polish as panel
from scripts import v6_innovation_probe as probe
from scripts import v6_language_score as metrics
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

SCORE = job.PLAN.with_name("innovation_test.json")
SPEC = bank.SPEC


def pairs(rows):
    groups = defaultdict(list)
    for i, (actor, text, _) in enumerate(rows):
        groups[actor, text].append(i)
    table = [
        (a, b) for g in groups.values() for a, b in combinations(g, 2) if rows[a, 2] != rows[b, 2]
    ]
    if not table or len(table) != panel.pair_count(rows.tolist()):
        raise ValueError("Missing paired readings")
    a, b = np.asarray(table, dtype=int).T
    if set(rows[a, 0]) != set(rows[:, 0]):
        raise ValueError("Incomplete matched speakers")
    return a, b


def summary(rows, logits):
    y = rows[:, 2]
    actors = rows[:, 0]
    subjects = np.unique(actors)
    if logits.shape != (len(rows), len(np.unique(y))) or not np.isfinite(logits).all():
        raise ValueError("Unexpected shape or magnitude")
    decisions = logits.argmax(1)
    hit = decisions == y
    result = metrics.stats(y, decisions, actors)
    a, b = pairs(rows)
    both = hit[a] & hit[b]
    margins = (logits[a, y[a]] - logits[a, y[b]]) - (logits[b, y[a]] - logits[b, y[b]])
    credit = (margins > 0) + 0.5 * (margins == 0)
    per_actor = np.asarray([hit[actors == s].mean() for s in subjects])

    def paired(v):
        return float(np.mean([v[actors[a] == s].mean() for s in subjects]))

    result["actor_macro_WA"] = result.pop("macro_speaker_WA")
    result["per_actor"] = per_actor.tolist()
    result["same_words"] = {
        "pairs": len(a),
        "both_correct": paired(both),
        "assignment": paired(credit),
        "both_count": int(both.sum()),
        "assignment_counts": [
            int((margins > 0).sum()),
            int((margins == 0).sum()),
            int((margins < 0).sum()),
        ],
    }
    return result, per_actor


def compare(a, b, draw):
    if (
        a.shape != b.shape
        or a.shape != (SPEC["speakers"],)
        or not np.isfinite([a, b]).all()
        or draw.ndim != 2
        or draw.shape[1] != len(a)
        or not len(draw)
        or draw.dtype.kind not in "iu"
        or draw.min() < 0
        or draw.max() >= len(a)
    ):
        raise ValueError("Unexpected paired draw")
    d = (a - b) * 100.0
    tail = (1 - SPEC["interval"]["confidence"]) / 2.0
    flips = np.asarray(list(product((-1, 1), repeat=len(d))))
    return {
        "delta_pp": float(d.mean()),
        "interval_pp": np.quantile(d[draw].mean(1), [tail, 1 - tail]).tolist(),
        "p": float((np.abs(flips @ d) >= abs(d.sum()) - 1e-10).mean()),
        "actors_won": int((d > 0).sum()),
        "actors_tied": int((d == 0).sum()),
        "actors_lost": int((d < 0).sum()),
    }


def passes(rows):
    g = SPEC["gate"]
    required = SPEC["contrast"]
    if not set(required) <= rows.keys():
        raise ValueError("Mandatory comparisons missing")
    return (
        rows[bank.SMALL]["delta_pp"] >= 100 * g["small_minimum"]
        and rows["continued_delta"]["delta_pp"] >= 100 * g["matched_width_minimum"]
        and all(
            rows[arm]["interval_pp"][0] > 0 and rows[arm]["actors_won"] > SPEC["speakers"] / 2
            for arm in required
        )
    )


def sensitivity(values):
    counts = np.asarray(panel.registered()["counts"])
    if values.shape != (len(counts),) or not np.isfinite(values).all():
        raise ValueError("Incomplete speaker diagnostics")
    result = {}
    for name, minimum in (("all_labels", 1), ("dense", 89)):
        use = counts.min(1) >= minimum
        result[name] = {"n": int(use.sum()), "actor_macro_WA": float(values[use].mean())}
    return result


def score():
    receipt = probe.sealed()
    rows = panel.checked()
    proof = committed(panel.PANEL)
    p = SPEC["interval"]
    n = SPEC["speakers"]
    draw = np.random.default_rng(p["seed"]).integers(n, size=(p["draws"], n))
    results = {}
    units = {}
    parity = {}
    for arm in bank.ARMS:
        results[arm], units[arm] = summary(rows, probe.read(arm, rows))
        if results[arm]["same_words"]["pairs"] != proof["pairs"]:
            raise ValueError("Unpaired line")
        if arm in (*job.ARMS, bank.SMALL, "continued", "wide", "ordered"):
            with np.load(bank.verified(arm), allow_pickle=False) as hidden:
                error = float(hidden["parity"])
                if int(hidden["ticks"]) != proof["ticks"] or not 0 <= error <= 0.00015:
                    raise ValueError("Invalid chunk parity")
                parity[arm] = error
    primary = SPEC["primary"]
    comparisons = {
        a: compare(units[primary], values, draw) for a, values in units.items() if a != primary
    }
    return {
        "predictions": digest(probe.PRED),
        "scorer": digest(Path(__file__)),
        "metrics": digest(Path(metrics.__file__)),
        "actors": n,
        "clips": len(rows),
        "train_test_pcm_overlap": receipt["train_test_pcm_overlap"],
        "parity": parity,
        "arms": results,
        "primary": primary,
        "comparisons": comparisons,
        "sensitivity": {arm: sensitivity(values) for arm, values in units.items()},
        "coverage": digest(panel.COVERAGE),
        "passed": passes(comparisons),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = score()
    if args.verify:
        if committed(SCORE) != result:
            raise ValueError("Replayed Polish results differ")
    else:
        write_once(SCORE, result)
    print(result["passed"], result["clips"], digest(SCORE))
