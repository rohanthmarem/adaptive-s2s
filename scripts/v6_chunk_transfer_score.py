import argparse
from pathlib import Path

import numpy as np

from scripts import v6_chunk_probe as fit
from scripts import v6_chunk_transfer as study
from scripts import v6_innovation_score as pl
from scripts import v6_surrey_score as en
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

CFG = study.DESIGN
MAIN = CFG["primary"]
CONTROLS = CFG["controls"]
MODELS = CONTROLS + CFG["arms"]


def criteria(english, polish):
    result = {}
    a, b = CFG["surrey"], CFG["polish"]
    for name in CFG["targets"]:
        if name not in english or name not in polish:
            raise ValueError("Missing paired comparator")
        x, y = english[name], polish[name]
        lo, hi = y["interval_pp"]
        if (
            not -1 <= x["shared"] <= 1
            or not 0 <= x["wins"] <= a["actors"]
            or not 0 <= y["actors_won"] <= b["actors"]
            or not -100 <= lo <= y["delta_pp"] <= hi <= 100
        ):
            raise ValueError("Invalid actor comparison")
        result["surrey_" + name] = x["shared"] >= a["min_gain"] and x["wins"] >= a["minimum_wins"]
        result["polish_" + name] = (
            y["delta_pp"] >= b["min_gain_pp"] and y["actors_won"] >= b["minimum_wins"] and lo > 0
        )
    return result


def agreement(observed, control, names):
    if any(
        name not in observed or name not in control or observed[name] != control[name]
        for name in names
    ):
        raise ValueError("Frozen comparison did not replay")


def range_without_one(values):
    x = np.asarray(values)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or np.abs(x).max() > 1:
        raise ValueError("Need multiple valid speaker differences")
    delta = (x.sum() - x) / (len(x) - 1)
    return [float(delta.min()), float(delta.max())]


def polish_report(ledger):
    rows = pl.panel.checked()
    reference = committed(pl.SCORE)
    if reference["train_test_pcm_overlap"] != 0 or len(rows) != CFG["polish"]["size"]:
        raise ValueError("Changed readout controls")
    points = {}
    actors = {}
    for arm in MODELS:
        if arm in CONTROLS:
            values = pl.probe.read(arm, rows)
        else:
            path, values = fit.polish_prediction(arm, False)
            fit.bound(path, ledger["files"]["polish/" + arm])
        points[arm], actors[arm] = pl.summary(rows, values)
    agreement(points, reference["arms"], CONTROLS)
    p = pl.SPEC["interval"]
    n = pl.SPEC["speakers"]
    draw = np.random.default_rng(p["seed"]).integers(n, size=(p["draws"], n))

    def comparison(a, b):
        diff = actors[a] - actors[b]
        return pl.compare(actors[a], actors[b], draw) | {
            "leave_one_out_pp": [100 * r for r in range_without_one(diff)]
        }

    return {
        "arms": points,
        "primary_minus": {name: comparison(MAIN, name) for name in MODELS if name != MAIN},
        "adapted_minus_converted": comparison("adapted", "converted"),
    }


def english_tables(ledger):
    schedule = CFG["surrey"]["protocols"]
    tables = {mode: {} for mode in schedule}
    prior = committed(en.study.FEATURES)
    for arm in CONTROLS:
        for path, meta, cuts in en.study.schedule(arm, prior):
            item = study.chunk.block(path, meta, False)
            en.study.check_predictions(item, cuts)
            tables[meta["mode"]].setdefault(arm, []).append(item["probs"][np.argsort(item["held"])])
    for arm in CFG["arms"]:
        for path, meta, prob in fit.english_predictions(arm, False):
            fit.bound(path, ledger["files"]["surrey/" + arm + "/" + path.stem])
            tables[meta["mode"]].setdefault(arm, []).append(prob)
    return {mode: {arm: np.stack(group[arm]) for arm in MODELS} for mode, group in tables.items()}


def english_report(ledger):
    rows = en.data.expected()
    reference = committed(en.data.RESULT)
    paper = CFG["surrey"]["paper"]
    results = {}

    def comparison(a, b):
        values = en.delta(rows, a, b)
        speakers = [v["shared"] for v in values["actors"].values()]
        return values | {"leave_one_out": range_without_one(speakers)}

    for mode, table in english_tables(ledger).items():
        points = {arm: en.measure(rows, table[arm]) for arm in MODELS}
        agreement(points, reference["modes"][mode]["arms"], CONTROLS)
        results[mode] = {
            "arms": points,
            "primary_minus": {
                arm: comparison(table[MAIN], v) for arm, v in table.items() if arm != MAIN
            },
            "adapted_minus_converted": comparison(table["adapted"], table["converted"]),
            "minus_published_unmatched_pp": {
                arm: {
                    key: 100 * points[arm]["all"][key] - expected for key, expected in paper.items()
                }
                for arm in MODELS
            },
        }
    return results


def score():
    ledger = fit.verified()
    english = english_report(ledger)
    polish = polish_report(ledger)
    checks = criteria(english["unseen"]["primary_minus"], polish["primary_minus"])
    if ledger != committed(study.PRED):
        raise ValueError("Prediction receipt changed")
    return {
        "plan": digest(study.PLAN),
        "predictions": digest(study.PRED),
        "scorer": digest(Path(__file__)),
        "primary": MAIN,
        "exploratory": True,
        "surrey": english,
        "polish": polish,
        "criteria": checks,
        "passed": all(checks.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = score()
    if args.verify:
        if result != committed(study.RESULT):
            raise ValueError("Replayed cross-language scores differ")
    else:
        write_once(study.RESULT, result)
    print(result["criteria"], digest(study.RESULT))
