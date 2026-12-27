import argparse
import json
import math
import runpy
import tempfile
from pathlib import Path

import numpy as np

from scripts import run_v6_paper_nv as launch
from scripts.v6_cache import digest

RESULT = launch.DESIGN.with_name("nv_paper_eval.json")
METRICS = ("WA", "UA", "WF1")


def check_fold(row, labels, held, epochs):
    ids, pred = np.array(row["ids"]), np.array(row["pred"])
    if (
        not np.array_equal(ids, held)
        or not np.issubdtype(ids.dtype, np.integer)
        or len(held) == 0
        or not 1 <= row["best_epoch"] <= epochs
        or not 0 <= row["validation_WA"] <= 1
        or not np.issubdtype(pred.dtype, np.integer)
        or pred.shape != ids.shape
        or not np.all((pred >= 0) & (pred < 8))
    ):
        raise ValueError("Wrong validation or evaluation predictions")
    counts = np.bincount(8 * labels[ids].astype(np.int64) + pred, minlength=64).reshape(
        8, 8
    )
    support = counts.sum(1)
    present = support > 0
    correct = counts.diagonal()
    weighted_f1 = (
        2 * correct * support / np.maximum(1, support + counts.sum(0))
    ).sum() / len(ids)
    scores = {
        "WA": correct.sum() / len(ids),
        "UA": (correct[present] / support[present]).mean(),
        "WF1": weighted_f1,
    }
    for metric, value in scores.items():
        if not math.isclose(row[metric], value, abs_tol=1e-12, rel_tol=0):
            raise ValueError(f"Wrong {metric} for fold")
    return ids, pred


def verify(records, labels, actors, rules, repeat):
    seeds = [repeat["first_observed"], *repeat["additional_fold_seeds"]]
    order = [(seed, stage) for seed in seeds for stage in repeat["splits"]]
    if (
        [(x["seed"], x["stage"]) for x in records] != order
        or len(labels) != 1440
        or len(np.unique(actors)) != 24
        or actors.shape != labels.shape
        or not np.all((labels >= 0) & (labels < 8))
        or not np.all(np.unique(actors, return_counts=True)[1] == 60)
    ):
        raise ValueError("Changed RAVDESS membership or fold order")
    reports = {stage: [] for stage in repeat["splits"]}
    hits = {stage: [] for stage in repeat["splits"]}
    for (seed, stage), rec in zip(order, records, strict=True):
        splits = (
            rules["clip_folds"](len(labels), seed)
            if stage == "clip"
            else rules["speaker_folds"](actors, seed)
        )
        parts = []
        for (_, _, held), fold in zip(splits, rec["folds"], strict=True):
            parts.append(check_fold(fold, labels, held, repeat["epochs"]))
        votes = launch.gather(parts, len(labels))
        means = {k: float(np.mean([fold[k] for fold in rec["folds"]])) for k in METRICS}
        hits[stage].append(votes == labels)
        reports[stage].append(means)
    return {stage: (np.stack(hits[stage]), values) for stage, values in reports.items()}


def summarize(hits, stats, actors, paired, controls):
    models = {}
    for name, results in stats.items():
        wa = hits[name].mean(1)
        if not np.allclose(wa, [row["WA"] for row in results], atol=1e-12, rtol=0):
            raise ValueError("Pooled WA does not match fold means")
        models[name] = {k: float(np.mean([row[k] for row in results])) for k in METRICS}
        models[name]["seeds"] = results
    comparisons = {}
    for ref in controls:
        names = [ref] + [k for k in stats if k != ref]
        data = np.stack([hits[k] for k in names], axis=2)
        comparisons[ref] = {}
        for label, i in [("all", 0), ("additional", 1)]:
            estimates = paired(data[i:].mean(0), actors)
            comparisons[ref][label] = dict(zip(names, estimates, strict=True))
    return {"models": models, "comparisons": comparisons}


def prior_buckets(actors, folds):
    if (
        folds.shape != actors.shape
        or not np.isin(folds, [-1, 0, 1, 2, 3, 4]).all()
        or any(len(np.unique(folds[actors == who])) != 1 for who in np.unique(actors))
    ):
        raise ValueError("Inconsistent prior exposure")
    masks = {
        "trained": (folds >= 0) & (folds < 4),
        "calibration": folds == 4,
        "untouched": folds == -1,
    }
    if any(
        (len(np.unique(actors[mask])), int(mask.sum())) != (count, count * 60)
        for mask, count in zip(masks.values(), [16, 3, 5], strict=True)
    ):
        raise ValueError("Unexpected RAVDESS exposure")
    return masks


def training_overlap(inputs, actors):
    base = launch.transfer.ROOT / "out"
    legacy = base / "causal_prosody_v4"
    manifest = json.loads(
        (base / "causal_prosody_v5_rank" / "ranking_metrics.json").read_bytes()
    )
    prior = manifest["metadata"]["frozen_v4_fingerprint"]
    original = legacy / "cache" / "affect_meta.json"
    if (
        prior != digest(legacy / "student.pt")
        or manifest["checkpoint_sha256"] != digest(inputs["v5.pt"])
        or digest(original) != launch.SPEC["metadata"]
    ):
        raise ValueError("Unverified v4 backbone in v5")
    records = [r for r in json.loads(original.read_bytes()) if r["corpus"] == "ravdess"]
    if not np.array_equal(actors, np.array([r["speaker"] for r in records])):
        raise ValueError("Wrong prior split order")
    return prior_buckets(actors, np.array([r["fold"] for r in records]))


def calculate(
    directory,
    receipt,
    source,
    labels,
    actors,
    primary,
    reference,
    controls,
    repeat,
    exposure=None,
):
    rules = runpy.run_path(str(source))
    results = {}
    for key in receipt["outputs"]:
        doc = json.loads((directory / f"{key}.json").read_bytes())
        results[key] = verify(doc["scores"], labels, actors, rules, repeat)
    out = {}
    for stage in repeat["splits"]:
        hits = {key: r[stage][0] for key, r in results.items()}
        stats = {key: r[stage][1] for key, r in results.items()}
        out[stage] = summarize(
            hits,
            stats,
            actors,
            rules["paired"],
            list(dict.fromkeys([reference, primary[1], *controls])),
        )
        if exposure is not None:
            out[stage]["posthoc_v4_exposure"] = {
                k: {
                    "actors": len(np.unique(actors[m])),
                    "clips": int(m.sum()),
                    "pooled_WA": {
                        name: float(values[:, m].mean())
                        for name, values in hits.items()
                    },
                }
                for k, m in exposure.items()
            }
        delta = out[stage]["comparisons"][primary[1]]["all"][primary[0]]
        print(
            stage,
            {k: round(row["WA"], 5) for k, row in out[stage]["models"].items()},
            delta,
        )
    return out


def run(job):
    if len(job) != 32 or any(c not in "0123456789abcdef" for c in job):
        raise ValueError("Expected one verified GPU run")
    folder = launch.RUNS / job
    design = launch.SPEC
    repeats = json.loads(launch.REPEAT.read_bytes())
    previous = json.loads(launch.DESIGN.with_name("paper_comparison.json").read_bytes())
    if previous["url"] != design["paper"]:
        raise ValueError("Unexpected paper reference")
    with tempfile.TemporaryDirectory() as d:
        files, request = launch.prepare(Path(d), job)
        receipt = launch.check(folder, request)
        labels, actors = launch.alignment(files["speech.npz"], design["identity"])
        stages = calculate(
            folder,
            receipt,
            files["paper_protocol.py"],
            labels,
            actors,
            design["primary"],
            repeats["reference"],
            ["partial12", "v5"],
            repeats,
            training_overlap(files, actors),
        )
    result = {
        "plan": digest(launch.DESIGN),
        "repeat": digest(launch.REPEAT),
        "scorer": digest(Path(__file__)),
        "arms": design["primary"] + design["controls"],
        "primary": design["primary"],
        "receipt": receipt,
        "prior_supervised_exposure": {
            "v5": "v4_RAVDESS_supervised_exclude_from_clean_comparisons"
        },
        "actors": 24,
        "clips": 1440,
        "draws": 10000,
        "published": previous["paper"]["RAVDESS_speech"],
        **stages,
    }
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    run(parser.parse_args().job)
