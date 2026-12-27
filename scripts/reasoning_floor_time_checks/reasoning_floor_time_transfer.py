from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from benchmark_reasoning_floor import donors
from reasoning_floor_data import ARCHIVE, EXPERIMENT, digest, line, save, sha
from reasoning_floor_time.reasoning_floor_time_controls import feedback
from reasoning_floor_time.reasoning_floor_time_data import LOCK, RESULT, split
from reasoning_floor_time.reasoning_floor_time_evidence import META
from reasoning_floor_time.reasoning_floor_time_fit import (
    EVALUATION,
    check_lock,
    committed,
)
from reasoning_floor_time.reasoning_floor_time_guard import HOME
from reasoning_floor_time.reasoning_floor_time_heads import FORECAST, Heads
from reasoning_floor_time.reasoning_floor_time_metrics import (
    COLUMNS,
    paired_change,
    selected,
    summary,
)
from reasoning_floor_time.reasoning_floor_time_score import reference_join, serialize

from .reasoning_floor_time_acoustic import (
    DIAGNOSTIC,
    THRESHOLDS,
    acoustic_policies,
    choose,
    evidence,
    log_odds,
    oracle,
    sigmoid,
    train,
)
from .reasoning_floor_time_boundaries import AFTER, slices

PLAN = EXPERIMENT / "reasoning_floor_time_checks_plan.json"
FREEZE = EXPERIMENT / "reasoning_floor_time_checks_lock.json"
REPORT = EXPERIMENT / "reasoning_floor_time_checks_results.json"
CACHE = HOME / "checks.npz"
EXPECTED = "17a3640133786bf4849e1f2eb839f9566d28179ec4a248414997298d0a23536e"


def config():
    if digest(PLAN) != EXPECTED:
        raise ValueError("Plan changed")
    plan = json.loads(PLAN.read_text())
    if (
        digest(RESULT) != plan["prior_readout_sha256"]
        or digest(LOCK) != plan["prior_lock_sha256"]
        or list(THRESHOLDS) != plan["route_thresholds"]
    ):
        raise ValueError("Source or original readout changed")
    paths = sorted(Path(__file__).resolve().parent.glob("reasoning_floor_time_*.py"))
    return check_lock(), committed(paths + [PLAN, RESULT])


def training(lock, part, names):
    if part not in ("fit", "calibrate"):
        raise ValueError("Reserved training cache")
    directory = HOME / sha(line(lock["source"]))
    path = directory / (part + ".npz")
    record = json.loads((directory / (part + ".json")).read_text())
    if (
        digest(path) != record["sha256"]
        or record["metadata"] != lock["calibration"][part]
    ):
        raise ValueError("Calibration checkpoint changed")
    with np.load(path, allow_pickle=False) as src:
        values = [src[key] for key in names]
    meta = values[0]
    if sha256(meta["id"].tobytes()).hexdigest() != record["metadata"]["anchor_sha256"]:
        raise ValueError("Anchor identity mismatch")
    return values


def held(part):
    meta = np.fromfile(HOME / f"{part}_meta.bin", dtype=META)
    forecast = np.fromfile(HOME / f"{part}_mixed.bin", dtype=FORECAST)
    if len(meta) != len(forecast):
        raise ValueError("Incomplete forecasts")
    return meta, forecast


def prior(scores):
    return 1 - scores["onset"][:, -1]


def calibrate(archive, sets, lock, profile):
    (train_key,) = training(lock, "fit", ("meta",))
    cal_key, x, y = training(lock, "calibrate", ("meta", "x", "y"))
    with np.load(HOME / "heads.npz", allow_pickle=False) as source:
        model = Heads(
            *(
                source["mixed_" + key]
                for key in ("mean", "scale", "grid", "weight", "temp")
            )
        )
    scores = model.predict_prefix(x)
    del x
    raw, _, profile["fit"] = slices(archive, sets["fit"], train_key)
    hold, _, profile["calibrate"] = slices(archive, sets["calibrate"], cal_key)
    params = train(raw, train_key, hold, cal_key, prior(scores))
    del raw
    fractions = evidence(hold, cal_key["overlap"], prior(scores), params)
    use = feedback(cal_key)
    controls = {
        task: choose(scores[use], fractions[use], cal_key[use], y[use], task)
        for task in ("role", "continuation")
    }
    return params, controls


def fit():
    lock, source = config()
    sets = split()
    profile = {}
    data = {}
    with ZipFile(ARCHIVE) as archive:
        params, controls = calibrate(archive, sets, lock, profile)
        print("Acoustic observation calibration frozen", flush=True)
        for part in EVALUATION:
            meta, scores = held(part)
            raw, strict, profile[part] = slices(archive, sets[part], meta)
            forecasts = evidence(raw, meta["overlap"], prior(scores), params)
            if not np.isfinite(forecasts).all():
                raise ValueError("Incomplete acoustic forecasts")
            data[part] = forecasts
            data[part + "_strict"] = strict
            del scores, raw
            print(part, "independent boundary check passed", flush=True)
    for j, (parameters, _) in enumerate(params):
        for name, value in zip(
            ("center", "scale", "weight", "base"), parameters, strict=True
        ):
            data[f"{name}_{j}"] = value
    with TemporaryDirectory(dir=HOME) as temp:
        path = Path(temp) / "probes.npz"
        np.savez(path, **data)
        report = {
            "source": source,
            "artifact_sha256": digest(path),
            "boundaries": profile,
            "shrinkage": [coef for _, coef in params],
            "selections": controls,
            "post_readout": True,
            "selection_data": "three_scenario_calibration_teams_only",
        }
        if CACHE.exists():
            if digest(CACHE) != digest(path):
                raise ValueError("Existing diagnostic predictions differ")
        else:
            path.replace(CACHE)
        save(FREEZE, report)
    print("Frozen diagnostic controls", digest(FREEZE))


def delay_aware(panel):
    results = {}
    for name in ("tree160", "direct20", "exact", "preserve_top", "bellman"):
        rows = panel["diagnostic"]["by_arm"][name]
        output = {}
        for key in ("all_at_delay", "selected_at_delay"):
            counts = np.array(rows[key])
            actual = np.arange(len(counts)) * 20
            delivery = actual + 80 * (actual > 0)
            output[key] = {
                "n": int(counts.sum()),
                "mean_with_known_80ms_evidence_lag": round(
                    float(np.average(delivery, weights=counts)), 5
                )
                if counts.any()
                else None,
                "after_wall_160": int(counts[delivery > 160].sum()),
            }
        results[name] = output
    return results


def onset_probe(meta, p):
    target = (meta["onset"] < AFTER).astype(float)
    return {
        "ms": [20 * j for j in range(AFTER + 1)],
        "brier": np.mean((p - target[:, None]) ** 2, axis=0).round(6).tolist(),
        "correct": np.sum((p >= 0.5) == target[:, None], axis=0).tolist(),
    }


def readout(scores, meta, outcomes, p, strict, task, controls, original):
    y = outcomes[task]
    groups = meta["team"]
    sensitivity = {}
    choices = {}
    for q in THRESHOLDS:
        policies = oracle(scores, meta["onset"], task, q) | acoustic_policies(
            scores, p, task, q
        )
        sensitivity[str(q)] = {
            k: summary(y, policies[k], groups, task) for k in DIAGNOSTIC
        }
        for key, rule in controls.items():
            if rule["threshold"] == q:
                choices[key] = policies[rule["name"]]
    if set(choices) != set(controls):
        raise ValueError("Missing frozen operating point")
    for arm in ("direct0", "direct20", "direct160", "tree20", "tree160", "exact"):
        first = sensitivity["0.75"][arm]
        baseline = original["policies"][arm]
        if first[:3] != baseline[:3] or first[8] != baseline[8]:
            raise ValueError("Changed prior decision " + arm)
    variants = oracle(scores, strict, task, 0.75)
    positive = {k: summary(y, v, groups, task) for k, v in variants.items()}
    source = donors(meta)
    moved = source != np.arange(len(meta))
    shifts = log_odds(p) - log_odds(p[:, 0:1])
    proxy = sigmoid(log_odds(p[:, 0:1]) + shifts[source])
    shuffled = {}
    for name in ("constant", "adaptive", "audio_exact"):
        rule = controls[name]
        contrast = acoustic_policies(scores, proxy, task, rule["threshold"])[
            rule["name"]
        ]
        shuffled[name] = paired_change(
            y[moved],
            selected(choices[name], moved),
            selected(contrast, moved),
            groups[moved],
            task,
        )
    return {
        "n": len(y),
        "fixed_thresholds": sensitivity,
        "strict_positive_gaps": positive,
        "calibration_chosen": {
            name: summary(y, v, groups, task) for name, v in choices.items()
        },
        "paired_against": {
            a + "_minus_" + b: paired_change(y, choices[a], choices[b], groups, task)
            for a, b in (
                ("adaptive", "constant"),
                ("adaptive", "immediate"),
                ("constant", "immediate"),
                ("audio_exact", "constant"),
                ("exact", "oracle_constant"),
            )
        },
        "same_threshold_against_audio160": {
            name: paired_change(
                y,
                choices[name],
                acoustic_policies(scores, p, task, controls[name]["threshold"])[
                    "audio160"
                ],
                groups,
                task,
            )
            for name in ("adaptive", "audio_exact")
        },
        "shuffled_rows": int(moved.sum()),
        "aligned_minus_shuffled_update": shuffled,
        "known_lag_schedule_ms": delay_aware(original),
    }


def score():
    lock, source = config()
    committed([FREEZE])
    frozen = json.loads(FREEZE.read_text())
    if source != frozen["source"] or digest(CACHE) != frozen["artifact_sha256"]:
        raise ValueError("Prior sensitivity lock mismatch")
    original = json.loads(RESULT.read_text())
    result = {
        "source_freeze_sha256": digest(FREEZE),
        "columns": list(COLUMNS),
        "post_readout": True,
        "onset_probe": {},
    }
    sets = split()
    with ZipFile(ARCHIVE) as archive, np.load(CACHE, allow_pickle=False) as data:
        for part in EVALUATION:
            meta, scores = held(part)
            truth = reference_join(
                archive, meta, sets[part], lock["datasets"][part]["counts"]
            )
            if sha256(truth.tobytes()).hexdigest() != original["outcome_hashes"][part]:
                raise ValueError("Underlying labels changed")
            use = feedback(meta)
            m, s, y, p, d = (
                meta[use],
                scores[use],
                truth[use],
                data[part][use],
                data[part + "_strict"][use],
            )
            del meta, scores
            result["onset_probe"][part] = onset_probe(m, p)
            for task in (
                ("role", "continuation") if part == "scenario" else ("continuation",)
            ):
                key = part + "_" + task
                result[key] = readout(
                    s, m, y, p, d, task, frozen["selections"][task], original[key]
                )
    text = serialize(result)
    if json.loads(text) != result:
        raise ValueError("Serialization mismatch")
    if REPORT.exists():
        if REPORT.read_text() != text:
            raise ValueError("Existing diagnostics differ")
    else:
        with REPORT.open("x") as handle:
            handle.write(text)
    print("Readout checks passed", digest(REPORT))
