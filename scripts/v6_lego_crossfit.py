import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import v6_lego as data
from scripts import v6_lego_score as evaluation
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once

DESIGN = data.DESIGN.with_name("lego_crossfit_plan.json")
PLAN = json.loads(DESIGN.read_bytes())
RESULT = data.DESIGN.with_name("lego_crossfit.json")


def history(x, calls):
    residual = np.zeros_like(x, dtype=float)
    delayed = np.zeros_like(x)
    for indices in calls:
        past = x[indices[:-1]]
        delayed[indices[1:]] = past
        residual[indices[1:]] = (
            x[indices[1:]]
            - np.cumsum(past, axis=0, dtype=float) / np.arange(1, len(indices))[:, None]
        )
    return residual, delayed


def observed(meta, calls):
    controls = np.empty((len(meta), 8))
    signals = np.empty((len(meta), 2))
    for indices in calls:
        counts = Counter()
        missing = 0
        for pos, i in enumerate(indices):
            item = meta[i]
            text = item["asr"]
            repeated = counts[text] if text else 0
            length = np.log(item["length"])
            controls[i] = [
                length,
                np.log1p(item["turn"]),
                item["barge_in"],
                bool(text),
                -item["low_asr_confidence"],
                repeated > 0,
                missing / max(pos, 1),
                np.log1p(repeated),
            ]
            counts[text] += 1
            missing += int(not text)
            signals[i] = [np.log(max(item["rms"], 1e-6)), length]
    delta, _ = history(signals, calls)
    return controls, np.column_stack([signals[:, 0], delta])


def prosody(x):
    if not len(x) or x.ndim != 2 or x.shape[1] != 42 or not np.isfinite(x).all():
        raise ValueError("Invalid speech observations")
    c = x[:, -10:].astype(float)
    voiced = c[c[:, 4] > 0, 1]
    f0 = [voiced.mean(), voiced.std()] if len(voiced) else [0.0, 0.0]
    return np.r_[c.mean(0), c.std(0), f0]


def extract(calls, meta):
    rows = []
    for shard in data.features()["shards"]:
        with np.load(data.ROOT / shard["name"]) as spectra:
            ticks = spectra["ticks"].astype(int) * 4
            xx = spectra["x"]
            if xx.shape != (ticks.sum(), 42):
                raise ValueError("Unexpected frame count")
            rows.extend(prosody(x) for x in np.split(xx, np.cumsum(ticks)[:-1]))
    context, level = observed(meta, calls)
    cue = np.column_stack([context, level, rows])
    designs = {
        "context": context,
        "context_level": np.column_stack([context, level]),
        "cue": cue,
    }
    for key in data.ARMS:
        with np.load(data.ROOT / f"{key}.npz") as saved:
            values = saved["pred"].astype(float)
        delta, _ = history(values, calls)
        voice = np.column_stack([values, delta])
        designs["cue_plus_" + key] = np.column_stack([cue, voice])
        if key in data.PLAN["primary"]:
            designs[key + "_only"] = voice
        if key == "joint":
            _, shifted = history(voice, calls)
            designs["cue_plus_shift"] = np.column_stack([cue, shifted])
    if set(designs) != (set(PLAN["primary"] + PLAN["features"]["controls"]) - {"rms"}):
        raise ValueError("Wrong comparator set")
    return designs


def pairs(calls, ratings):
    groups = [evaluation.ordered(g, ratings) for g in calls]
    groups = [(i, j) for i, j in groups if len(i)]
    if not groups:
        raise ValueError("No training comparisons")
    weights = np.concatenate(
        [np.full(len(i), 1 / (len(groups) * len(i))) for i, j in groups]
    )
    low, high = (np.concatenate(out) for out in zip(*groups, strict=True))
    return low, high, weights


def prediction(x, beta):
    return np.einsum("ij,j->i", x, beta, optimize=False)


def solve(x, w):
    size = x.shape[1]
    strength = PLAN["penalty"]
    cfg = PLAN["solver"]
    beta = np.zeros(size)
    ridge = np.eye(size) * strength
    if not np.isfinite(x).all() or np.any(w <= 0) or not np.isclose(w.sum(), 1):
        raise ValueError("Invalid logistic inputs")
    for _ in range(cfg["steps"]):
        logits = prediction(x, beta)
        p = np.exp(-np.logaddexp(0, logits))
        grad = strength * beta - np.einsum("ij,i->j", x, p * w, optimize=False)
        if np.linalg.norm(grad, ord=np.inf) < cfg["tol"]:
            return beta
        curvature = (w * p * (1 - p))[:, None] * x
        hessian = ridge + np.einsum("ij,ik->jk", curvature, x, optimize=False)
        direction = np.linalg.solve(hessian, grad)
        if not np.allclose(prediction(hessian, direction), grad, rtol=1e-9, atol=1e-10):
            raise ValueError("Failed linear solve verification")
        beta -= direction
    raise ValueError("Non-converged ranking model")


def crossfit(designs, calls, y):
    if any(x.shape[0] != len(y) or not np.isfinite(x).all() for x in designs.values()):
        raise ValueError("Malformed training table")
    forecasts = {key: np.full(len(y), np.nan) for key in designs}
    summaries = []
    indices = np.arange(len(calls))
    if not np.array_equal(np.sort(np.concatenate(calls)), np.arange(len(y))):
        raise ValueError("Some calls are missing or duplicated")
    for held in np.array_split(indices, PLAN["folds"]):
        train = [calls[k] for k in np.setdiff1d(indices, held)]
        rows = np.concatenate(train)
        test = np.concatenate([calls[k] for k in held])
        i, j, w = pairs(train, y)
        for key, x in designs.items():
            fit = x[rows]
            normalized = np.clip(
                (x - fit.mean(0)) / np.maximum(fit.std(0), PLAN["min_scale"]),
                -PLAN["clip"],
                PLAN["clip"],
            )
            beta = solve(normalized[j] - normalized[i], w)
            forecasts[key][test] = prediction(normalized[test], beta)
        summaries.append(
            {
                "train": len(train),
                "held": len(held),
                "pairs": len(i),
                "predictions": len(test),
            }
        )
    if not all(np.isfinite(f).all() for f in forecasts.values()):
        raise ValueError("Incomplete cross-validation")
    return forecasts, summaries


def run():
    seal, meta, controls = evaluation.prepare()
    if (
        seal != json.loads(evaluation.LOCK.read_bytes())
        or digest(evaluation.RESULT) != PLAN["base"]
        or digest(data.DESIGN) != PLAN["design"]
    ):
        raise ValueError("Changed phone forecasts or labels")
    calls = evaluation.grouped(meta)
    designs = extract(calls, meta)
    with zipfile.ZipFile(data.ZIP) as archive:
        ratings = [label for _, label in data.interactions(archive, True)]
    lookup = {key: i for i, key in enumerate(data.PLAN["labels"])}
    y = np.array([lookup.get(k, -1) for k in ratings])
    forecasts, folds = crossfit(designs, calls, y)
    forecasts["rms"] = controls["rms"]
    primary, reference = PLAN["primary"]
    contrasts = [(primary, key) for key in forecasts if key != primary] + [
        (reference, "rms"),
        ("context_level", "rms"),
        ("joint_only", "v5_only"),
    ]
    results = evaluation.measure(meta, ratings, forecasts, contrasts)
    expected = json.loads(evaluation.RESULT.read_bytes())["subsets"]
    if set(results) != set(expected) or any(
        results[key]["arms"]["rms"] != expected[key]["arms"]["rms"] for key in results
    ):
        raise ValueError("Changed evaluation membership or RMS control")
    sha = {
        k: hashlib.sha256(x.astype("<f8").tobytes()).hexdigest()
        for k, x in forecasts.items()
    }
    output = {
        "plan": digest(DESIGN),
        "code": digest(Path(__file__)),
        "folds": folds,
        "forecasts": sha,
        "primary": PLAN["primary"],
        "results": results,
        "live_default": False,
    }
    write_once(RESULT, output)
    print(results["all"]["comparisons"][primary + "-" + reference])


if __name__ == "__main__":
    run()
