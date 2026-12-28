from pathlib import Path

import numpy as np

from scripts import v6_resd as data
from scripts import v6_resd_probe as probe
from scripts.v6_cache import digest

OUTPUT = data.PLAN.with_name("resd_test.json")
SPEC = data.SPEC["test"]


def metrics(y, pred, classes):
    if (
        y.ndim != 1
        or pred.ndim != 2
        or pred.shape[1] != len(y)
        or not pred.size
        or y.dtype.kind not in "ui"
        or pred.dtype.kind not in "ui"
        or (pred >= classes).any()
        or (pred < 0).any()
        or (y >= classes).any()
        or (y < 0).any()
    ):
        raise ValueError("Invalid class inventory")
    count = np.bincount(y, minlength=classes)
    present = count > 0
    acc = (pred == y).mean(1)
    hits = np.stack([np.bincount(y[row == y], minlength=classes) for row in pred])
    assigned = np.stack([np.bincount(row, minlength=classes) for row in pred])
    recall = hits[:, present] / count[present]
    f1 = (2 * hits[:, present]) / (assigned[:, present] + count[present])
    return {
        "rows": len(y),
        "WA": float(acc.mean()),
        "UA": float(recall.mean()),
        "WF1": float(np.average(f1, weights=count[present], axis=1).mean()),
        "per_class": [float(hits[:, i].mean() / n) if n else None for i, n in enumerate(count)],
        "range_WA": [float(acc.min()), float(acc.max())],
        "by_seed_WA": acc.tolist(),
    }


def paired(a, b, ids):
    if (
        a.ndim != 1
        or a.shape != b.shape
        or len(ids) != len(a)
        or not len(ids)
        or not np.isfinite(a - b).all()
    ):
        raise ValueError("Expected paired test rows")
    diff = a - b
    _, groups, counts = np.unique(ids, return_inverse=True, return_counts=True)
    totals = np.bincount(groups, weights=diff)
    params = SPEC["uncertainty"]
    rng = np.random.default_rng(params["seed"])
    delta = []
    for i in range(0, params["draws"], 500):
        draws = rng.integers(len(counts), size=(min(500, params["draws"] - i), len(counts)))
        delta.extend(totals[draws].sum(1) / counts[draws].sum(1))
    return {
        "units": len(counts),
        "delta": float(diff.mean()),
        "ci": np.quantile(delta, [0.025, 0.975]).tolist(),
        "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()),
    }


def panel(truth, pred, keys):
    if not len(truth):
        return None
    scores = {name: metrics(truth, values, probe.CLASSES) for name, values in pred.items()}
    hit = {name: (values == truth).mean(0) for name, values in pred.items()}
    new, old = SPEC["primary_contrast"]
    return {
        "rows": len(truth),
        "class_count": np.bincount(truth, minlength=probe.CLASSES).tolist(),
        "models": scores,
        "primary": paired(hit[new], hit[old], keys),
        "secondary_delta": {k: float(np.mean(hit[new] - hit[k])) for k in SPEC["secondary"]},
    }


def evaluate(record, results, labels):
    classes = sorted(set(record["train"]))
    groups = {part: [b for b in record["blocks"] if b["split"] == part] for part in data.SPLITS}
    values = np.array([classes.index(k) for k in labels])
    if len(values) != probe.HELD or set(labels) != set(classes):
        raise ValueError("Incomplete test labels")
    train, test = [[key for b in blocks for key in b["ids"]] for blocks in groups.values()]
    rates = np.array([rate for b in groups["test"] for rate in b["rates"]])
    duplicate, keep = data.overlap(train, test)
    if len(test) != len(values) or len(keep) != len(rates):
        raise ValueError("Test rows changed")

    def take(mask):
        return panel(
            values[mask], {k: v[:, mask] for k, v in results.items()}, np.asarray(test)[mask]
        )

    all_rows = take(np.ones(len(test), dtype=bool))
    distinct = take(keep)
    rate_slices = {str(rate): take(rates == rate) for rate in np.unique(rates)}
    primary = all_rows["primary"]
    rules = SPEC["rules"]
    flags = {
        "minimum_gain": primary["delta"] >= rules["mean_gain"],
        "interval": primary["ci"][0] > rules["lower_bound"],
        "dedup": distinct is not None
        and distinct["primary"]["delta"] >= rules["minimum_dedup_gain"],
    }
    return {
        "classes": classes,
        "all": all_rows,
        "overlap": duplicate,
        "without_exact_overlap": distinct,
        "per_original_rate": rate_slices,
        "criteria": flags,
        "pass": all(flags.values()),
    }


def score():
    stamp = data.committed(data.SEALED)
    record = data.inventory()
    predictions, expected = probe.gather(record)
    if expected != stamp:
        raise ValueError("Prediction receipt changed before scoring")
    labels = list(data.column("test", "emotion", locked=True))
    report = evaluate(record, predictions, labels)
    report.update(
        plan=digest(data.PLAN), predictions=digest(data.SEALED), scorer=digest(Path(__file__))
    )
    data.lock(OUTPUT, report)
    print(report["all"]["primary"], report["criteria"], report["pass"])


if __name__ == "__main__":
    score()
