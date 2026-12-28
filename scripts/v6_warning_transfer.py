from __future__ import annotations

import json
import re
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from scripts.v6_turn_warning_data import (
    ARCHIVE,
    CACHE,
    EXP,
    LOCK,
    archived_rows,
    checked,
    histories,
    read,
    require,
)
from scripts.v6_turn_warning_model import rolling, weight, workspace
from scripts.v6_turn_warning_score import (
    EVAL,
    REDUCE,
    UTILITIES,
    censoring,
    cluster_draws,
    estimate,
    evaluate,
    score,
    time_sensitivity,
)

PLAN = EXP / "warning_transfer_plan.json"
SPEC = json.loads(PLAN.read_bytes())
ARMS = tuple(SPEC["arms"])
VOICES = ("joint", "joint_past", "lag")
EXPERIMENT = EXP / "turn_warning_results.json"


def forecasts(folder, manifest):
    require(manifest["index"] == SPEC["index"], "Wrong clip index")
    pair = {"index": SPEC["index"], "predictions": {}, "sources": {}}
    arrays = {}
    for name, spec in SPEC["arms"].items():
        key = spec["checkpoint_key"]
        checkpoint = manifest["sources"][key]
        require(re.fullmatch("[a-f0-9]{64}", checkpoint), "Bad checkpoint hash")
        digest = manifest["predictions"][name]
        path = checked(folder / spec["file"], digest)
        with np.load(path, allow_pickle=False) as pack:
            require(
                set(pack.files) == {"pred", "index", "inputs"}, "Wrong archive fields"
            )
            require(
                pack["index"].shape == pack["inputs"].shape == (),
                "Scalar metadata required",
            )
            require(str(pack["index"]) == SPEC["index"], "Stale index")
            inputs = json.loads(str(pack["inputs"]))
            require(
                isinstance(inputs, dict) and inputs.get(key) == checkpoint,
                "Wrong checkpoint",
            )
            values = pack["pred"]
        require(
            values.shape == tuple(SPEC["schema"]["pred"])
            and values.dtype.kind == "f"
            and np.isfinite(values).all(),
            "Bad forecast",
        )
        arrays[name] = values.astype(float)
        pair["predictions"][name] = digest
        pair["sources"][key] = checkpoint
    require(len(set(pair["sources"].values())) == 2, "Duplicate checkpoint")
    pair["identical_values"] = np.array_equal(*arrays.values())
    return pair, arrays


def voice_indices(index, rows):
    sessions = {entry["call"] for entry in index}
    voice = [
        (int(r[0]), int(r[47]))
        for r in rows
        if int(r[0]) in sessions and r[3] in ("complete", "no match") and r[25] == "voice"
    ]
    lookup = {(m["call"], m["turn"]): i for i, m in enumerate(index)}
    require(
        len(lookup) == len(index)
        and len(set(voice)) == len(voice)
        and set(voice) <= lookup.keys(),
        "Incomplete voice join",
    )
    return np.array(sorted(lookup[key] for key in voice), dtype=int)


def substitute(data, prediction):
    require(prediction.shape == (len(data.call), 3), "Bad voice population")
    voice = np.column_stack((prediction, prediction[:, 1] - prediction[:, 0]))
    previous, means, _ = histories(voice, data.call)
    delta = voice - means
    delta[data.first] = 0
    blocks = data.blocks | {
        "joint": np.column_stack((voice, delta)),
        "joint_past": np.column_stack((previous, means)),
        "lag": np.column_stack((previous, previous - means)),
    }
    return replace(data, blocks=blocks)


def matched_corpus(arrays):
    seal = json.loads(
        checked(EXP / "lego_predictions.json", SPEC["seal_sha256"]).read_bytes()
    )
    reference = json.loads(checked(EXPERIMENT, SPEC["warning"]).read_bytes())
    for path, digest in reference["provenance"]["sha256"].items():
        checked(Path(path), digest)
    source = json.loads(checked(EXP / "lego_plan.json", LOCK["plan"]).read_bytes())
    index = json.loads(checked(CACHE / "index.json", SPEC["index"]).read_bytes())
    with zipfile.ZipFile(checked(ARCHIVE, source["archive"])) as archive:
        indices = voice_indices(
            index["meta"], archived_rows(archive, "interactions", source["csv"])
        )
    del index
    data = read()
    with np.load(
        checked(CACHE / "joint.npz", seal["predictions"]["joint"]), allow_pickle=False
    ) as pack:
        control = substitute(data, pack["pred"].astype(float)[indices])
    require(
        all(np.array_equal(data.blocks[k], control.blocks[k]) for k in VOICES),
        "Original voice parity failed",
    )
    return data, {k: v[indices] for k, v in arrays.items()}, reference["results"]


def calibration(ids, y, p):
    w = weight(ids)
    bins = np.searchsorted(SPEC["calibration"]["edges"][1:-1], p, side="right")
    mass, forecast, observed = [
        np.bincount(
            bins, weights=w * v, minlength=len(SPEC["calibration"]["edges"]) - 1
        )
        for v in (1.0, p, y)
    ]
    return {
        "mean_forecast": float(forecast.sum()),
        "mean_observed": float(observed.sum()),
        "mean_forecast_minus_observed": float(forecast.sum() - observed.sum()),
        "absolute_calibration_error_fixed_bins": float(abs(forecast - observed).sum()),
        "bins": [
            {"mass": float(m), "forecast": float(a / m), "observed": float(b / m)}
            if m
            else None
            for m, a, b in zip(mass, forecast, observed, strict=True)
        ],
    }


def current_increment(ids, y, tables, mask, draws):
    def gain(table):
        return (table["lag"][mask] - y) ** 2 - (table["joint"][mask] - y) ** 2

    delta = gain(tables["wide"]) - gain(tables["continued"])
    groups = np.unique(ids, return_inverse=True)[1]
    points = np.bincount(groups, weights=delta) / np.bincount(groups)
    samples = cluster_draws(points[:, None, None], draws)
    return estimate(points, samples[:, 0, 0])


def compare(data, tables, draws):
    wide, continued, reference = (tables[k] for k in ("wide", "continued", "original"))
    offered = np.isfinite(wide["joint"])
    require(
        all(
            np.array_equal(np.isfinite(p), offered)
            for rows in tables.values()
            for p in rows.values()
        ),
        "Different coverage",
    )
    mask = offered & (data.target >= 0)
    arms = {
        "joint": wide["joint"],
        "past": continued["joint"],
        "original": reference["joint"],
        "lag": wide["lag"],
        "base": wide["base"],
    }
    names = {
        "joint": "wide",
        "past": "continued",
        "original": "original",
        "lag": "wide_lag",
        "base": "base",
    }
    panels = {}
    for key, selected in (
        ("all", mask),
        ("new_onset", mask & (data.current == 0)),
        ("persistence", mask & (data.current == 1)),
        ("unknown_current", mask & (data.current < 0)),
        ("current_complete", mask & data.recognized),
        ("current_no_match", mask & ~data.recognized),
        ("first_spoken", mask & data.first),
    ):
        if not selected.any():
            panels[key] = {"scored": 0}
            continue
        ids, y = data.call[selected], data.target[selected]
        trial = score(data, arms, selected, list(arms), draws)
        prior = score(
            data,
            {"joint": continued["joint"], "past": reference["joint"]},
            selected,
            ["past", "joint"],
            draws,
        )
        checks = {
            "wide_over_continued": trial["gains"]["joint_over_past"],
            "wide_over_original": trial["gains"]["joint_over_original"],
            "continued_over_original": prior["gains"]["joint_over_past"],
            "wide_minus_continued_current_over_lag_brier_gain": current_increment(
                ids, y, tables, selected, draws
            ),
        }
        panels[key] = {"scored": len(y), "calls": trial["calls"], **checks}
        if key in ("all", "new_onset"):
            panel_arms = {names[k]: p for k, p in arms.items()} | {
                "continued_lag": continued["lag"],
                "original_lag": reference["lag"],
                "words": reference["log_history_words"],
                "wide_past": wide["past"],
                "continued_past": continued["past"],
            }
            panels[key]["calibration"] = {
                k: calibration(ids, y, p[selected]) for k, p in panel_arms.items()
            }
    bounds = censoring(data, arms, offered)
    for field in ("all_alerts", "unobserved_alerts"):
        bounds[field] = {names[k]: v for k, v in bounds[field].items()}
    bounds["wide_over_continued_value_bounds_per100"] = bounds.pop(
        "joint_over_past_all_opportunities_call_value_bounds_per100"
    )
    return {
        "panels": panels,
        "wide_vs_continued_censoring": bounds,
        "wide_vs_continued_dates": time_sensitivity(data, arms, mask),
    }


def check_controls(report, expected, original):
    if original:
        require(report == expected, "Original replay changed")
        return
    for key, value in expected["forecast_fingerprint"].items():
        if key not in {"past", "lag", "joint"}:
            require(report["forecast_fingerprint"][key] == value, "Control changed")
    for actual, frozen in zip(report["folds"], expected["folds"], strict=True):
        require(
            all(actual[k] == v for k, v in frozen.items() if k != "steps"),
            "Changed split",
        )
    require(
        report["censoring"]["excluded"] == expected["censoring"]["excluded"],
        "Changed censoring",
    )
    for key, row in expected["panels"].items():
        require(
            all(
                report["panels"][key].get(k) == row.get(k)
                for k in ("scored", "calls", "positives", "calls_with_both")
            ),
            "Panel drift",
        )


def replay(data, arrays, original, draws=EVAL["draws"]):
    corpus = {"original": data} | {k: substitute(data, arrays[k]) for k in ARMS}
    buffer = workspace(data.blocks)
    common = {}
    results = {}
    for mode in ("expanding", "transport"):
        tables = {}
        reports = {}
        for name, trial in corpus.items():
            rows, folds, _ = rolling(trial, mode == "transport", buffer)
            tables[name] = rows
            on_day = {k: v[data.day == 4] for k, v in rows.items()}
            if mode == "expanding":
                common[name] = on_day
            else:
                require(
                    all(np.array_equal(common[name][k], v) for k, v in on_day.items()),
                    "Future day affected prediction",
                )
            report = evaluate(data, rows, draws) | {"folds": folds}
            check_controls(report, original[mode], name == "original")
            if name != "original":
                reports[name] = report
        results[mode] = {
            "replacements_in_joint_slot": reports,
            **compare(data, tables, draws),
        }
    return {"decision": decision(results), **results}


def decision(results):
    main = results["expanding"]
    full = main["panels"]["all"]
    primary = full["wide_over_continued"]
    lag = main["replacements_in_joint_slot"]["wide"]["panels"]["all"]["gains"][
        "joint_over_lag"
    ][REDUCE]
    metric = "absolute_calibration_error_fixed_bins"
    tests = [
        primary[REDUCE]["paired95"][0] > 0,
        lag["paired95"][0] > 0,
        results["transport"]["panels"]["all"]["wide_over_continued"][REDUCE]["estimate"]
        > 0,
        main["panels"]["new_onset"]["wide_over_continued"][REDUCE]["estimate"] > 0,
        primary[UTILITIES[-1]]["estimate"] > 0,
        full["calibration"]["wide"][metric] <= full["calibration"]["continued"][metric],
    ]
    return {
        "primary": primary[REDUCE],
        "criteria": dict(
            zip(SPEC["decision"]["required_descriptive_checks"], tests, strict=True)
        ),
        "posthoc": True,
        "selected": False,
        "live": False,
    }
