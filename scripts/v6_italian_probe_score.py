import json
from pathlib import Path

import numpy as np

from scripts import run_v6_italian_probe as train
from scripts import v6_italian_data as data
from scripts import v6_italian_score as score
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once

MEASURES = (
    "uar_plurality",
    "uar_expressed",
    "accuracy_expressed",
    "accuracy_plurality",
    "cross_entropy",
    "brier",
    "expected_agreement",
    "top1_rater_agreement",
    "mean_rater_brier",
)
KEYS = (
    "accuracy_plurality",
    "accuracy_expressed",
    "cross_entropy",
    "expected_agreement",
    "brier",
)
TEST = data.EXP / "italian_probe_test.json"


def recall_change(labels, changes, actors, draws=score.POLICY["resamples"]):
    if (
        changes.ndim != 2
        or changes.shape[1] != len(actors)
        or labels.shape != (len(actors),)
        or not np.isfinite(changes).all()
        or not changes.shape[0]
        or set(labels) != set(range(score.COUNT))
        or draws < 1
    ):
        raise ValueError("Invalid paired recall data")
    clusters, group = np.unique(actors, return_inverse=True)
    m = len(clusters)
    if m < 2:
        raise ValueError("Need independent speakers")
    index = score.COUNT * group + labels
    counts = np.bincount(index, minlength=m * score.COUNT).reshape(m, -1)
    totals = np.stack(
        [
            np.bincount(index, weights=x, minlength=m * score.COUNT).reshape(m, -1)
            for x in changes
        ]
    )
    by_seed = (totals.sum(1) / counts.sum(0)).mean(1)
    diffs = totals.mean(axis=0)
    rng = np.random.default_rng(score.POLICY["seed"])
    samples = []
    for a in range(0, draws, 250):
        rows = min(250, draws - a)
        ids = rng.integers(m, size=(rows, m)) + np.arange(rows)[:, None] * m
        weights = np.bincount(ids.ravel(), minlength=rows * m).reshape(rows, m)
        support = weights @ counts
        keep = support.min(1) > 0
        samples.append(((weights[keep] @ diffs) / support[keep]).mean(1))
    estimates = np.concatenate(samples)
    if not len(estimates):
        raise ValueError("No complete bootstrap samples")
    return {
        "delta": float(by_seed.mean()),
        "seed_delta": by_seed.tolist(),
        "clusters": m,
        "missing_class_draws": int(draws - len(estimates)),
        "interval95": np.quantile(estimates, [0.025, 0.975]).tolist(),
    }


def summarize(ann, logits):
    if len(logits) < 2:
        raise ValueError("Need replicated seeds")
    rows = [score.metrics(ann, x, x) for x in logits]
    per = [score.per_clip(ann, x, x) for x in logits]
    metrics = {k: np.array([r[k] for r in rows]) for k in MEASURES}
    summary = {
        "mean": {k: float(x.mean()) for k, x in metrics.items()},
        "sd": {k: float(x.std(ddof=1)) for k, x in metrics.items()},
        "seeds": {k: x.tolist() for k, x in metrics.items()},
        "plurality_ties": rows[0]["plurality_ties"],
    }
    for k in ("consensus", "untied", "disagreement"):
        n = rows[0][k]["n"]
        summary[k] = {"n": n}
        if n:
            summary[k].update(
                {key: float(np.mean([r[k][key] for r in rows])) for key in per[0]}
            )
    for k in ("plurality_confusion", "expressed_confusion"):
        summary[k + "_sum"] = np.sum([row[k] for row in rows], axis=0).tolist()
    return summary, {k: np.stack([r[k] for r in per]) for k in KEYS}


def compare(ann, left, right):
    delta = {}
    for k in KEYS:
        if left[k].shape != right[k].shape:
            raise ValueError("Unpaired seeds")
        delta[k] = left[k] - right[k]
    result = {k: score.paired(values, ann.actors) for k, values in delta.items()}
    for k in ("expressed", "plurality"):
        result["uar_" + k] = recall_change(
            getattr(ann, k), delta["accuracy_" + k], ann.actors
        )
    return result


def contrasts():
    controls = ["continued", *train.SPEC["controls"], "causal42", "rms_duration"]
    return (
        [
            (f"wide.{label}", f"{base}.{label}")
            for label in ("distribution", "plurality", "expressed")
            for base in controls
        ]
        + [("continued.distribution", "joint.distribution")]
        + [
            (f"{name}.distribution", f"{name}.{label}")
            for name in train.SPEC["models"]
            for label in ("plurality", "expressed")
        ]
    )


def records():
    lock = score.read_committed(train.LOCK)
    request = lock["request"]
    trial = train.identifier(request["job"])
    receipt = trial / "receipt.json"
    job = trial / "request.json"
    outcome = lock["outcomes"]
    if (
        json.loads(job.read_bytes()) != request
        or digest(job) != outcome["request"]
        or digest(receipt) != lock["receipt"]
        or json.loads(receipt.read_bytes()) != outcome
        or request["code"] != digest(Path(train.__file__))
        or request["scoring"] != digest(Path(score.__file__))
        or request["files"][train.PROGRAM] != digest(Path(train.worker.__file__))
        or request["files"][data.PLAN.name] != digest(data.PLAN)
        or set(outcome["outputs"]) != set(train.SPEC["models"])
        or set(lock["replay"]) != set(train.SPEC["models"])
    ):
        raise ValueError("Changed study or selection")
    forecasts = {}
    for name, row in outcome["outputs"].items():
        path = trial / (name + ".npz")
        if (
            digest(path) != row["weights_and_scores"]
            or list(row["runs"]) != train.result_keys()
        ):
            raise ValueError("Invalid prediction file or ordering")
        with np.load(path, allow_pickle=False) as pack:
            for label in train.SPEC["labels"]:
                forecasts[f"{name}.{label}"] = [
                    pack[f"{label}.{s}.test"] for s in train.SPEC["seeds"]
                ]
    return request, forecasts


def run():
    manifest, forecasts = records()
    with data.archive() as z:
        files = data.order(z)
        if data.key(files) != manifest["inventory"]:
            raise ValueError("Changed speech inventory")
        ann, audit = score.annotations(z, files)
    ann = ann.subset(ann.partition == "test")
    results = {}
    perf = {}
    for key, x in forecasts.items():
        results[key], perf[key] = summarize(ann, x)
    comparisons = {}
    for a, b in contrasts():
        comparisons[a + "/" + b] = compare(ann, perf[a], perf[b])
        for k, stats in comparisons[a + "/" + b].items():
            delta = results[a]["mean"][k] - results[b]["mean"][k]
            if not np.isclose(delta, stats["delta"], rtol=0, atol=1e-12):
                raise ValueError("Unmatched seed scores")
    primary = next(iter(comparisons))
    summary = {
        "protocol": digest(data.PLAN),
        "selection": digest(train.LOCK),
        "program": digest(Path(__file__)),
        "seed_order": train.SPEC["seeds"],
        "audit": audit,
        "n": len(ann.actors),
        "actors": len(set(ann.actors)),
        "classes": score.CLASSES,
        "plurality_counts": np.bincount(ann.plurality).tolist(),
        "expressed_counts": np.bincount(ann.expressed).tolist(),
        "arms": results,
        "primary": primary,
        "primary_metric": "uar_plurality",
        "comparisons": comparisons,
    }
    write_once(TEST, summary)
    print(primary, comparisons[primary]["uar_plurality"])


if __name__ == "__main__":
    run()
