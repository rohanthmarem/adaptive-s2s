import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from scripts.v6_cache import cached, digest
from scripts.v6_coraa import CFG, FEATURES, PROTOCOL, WORK, identity, inventory


def fit(x, y, test):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rule = CFG["training"]
    options = {k: rule[k] for k in ("C", "class_weight", "max_iter", "tol")}
    scaler = StandardScaler().fit(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = LogisticRegression(**options).fit(scaler.transform(x), y)
    return model.predict_proba(scaler.transform(test))[:, 1]


def predict(x, y, keys, held, estimator=fit):
    if x.ndim != 2 or len(x) != len(keys) or not np.isfinite(x).all():
        raise ValueError("Invalid representation")
    scores = np.full(held.sum(), np.nan)
    for source in np.unique(keys[held]):
        train = ~held & (keys != source)
        target = held & (keys == source)
        if np.unique(y[train]).size != 2:
            raise ValueError("Missing training class")
        scores[target[held]] = estimator(x[train], y[train], x[target])
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Incomplete probabilities")
    return scores


def contrasts(scores, y, groups, samples, matched=False):
    pairs = 0
    by_source = []
    for source in np.unique(groups):
        positive = np.flatnonzero((groups == source) & (y == 1))
        negative = np.flatnonzero((groups == source) & (y == 0))
        a, b = np.repeat(positive, len(negative)), np.tile(negative, len(positive))
        if matched:
            keep = 5 * np.maximum(samples[a], samples[b]) <= 6 * np.minimum(samples[a], samples[b])
            a, b = a[keep], b[keep]
        if len(a):
            pairs += len(a)
            by_source.append([0.5 + 0.5 * np.sign(s[a] - s[b]).mean() for s in scores.values()])
    if not by_source:
        return None
    n = len(by_source)
    cfg = CFG["bootstrap"]
    values = np.array(by_source).T
    idx = np.random.default_rng(cfg["seed"]).integers(0, n, size=(cfg["draws"], n))
    ref = values[list(scores).index("v5")]
    effects = {}
    for key, v in zip(scores, values, strict=True):
        if key == "v5":
            continue
        d = v - ref
        ci = np.quantile(d[idx].mean(1), [0.025, 0.975]).tolist() if n > 1 else None
        effects[key] = {"delta": float(d.mean()), "ci95": ci}
    return {
        "groups": n,
        "pairs": pairs,
        "mean": dict(zip(scores, values.mean(1).tolist(), strict=True)),
        "vs_v5": effects,
    }


def evaluate():
    from sklearn.metrics import average_precision_score, roc_auc_score
    from threadpoolctl import threadpool_limits

    rows = inventory()
    keys = np.array([r.source for r in rows])
    held = np.array([r.test for r in rows])
    y = np.array([r.active for r in rows])
    scores, weights = {}, {}
    with threadpool_limits(limits=1):
        for name in FEATURES:
            meta = identity(name, rows)
            p = WORK / f"{name}.npz"
            if not cached(p, meta):
                raise ValueError(f"Unverified {name} input")
            with np.load(p) as z:
                if name == "raw":
                    lengths = z["samples"]
                    scores["duration"] = predict(lengths[:, None] / 16000, y, keys, held)
                else:
                    weights[name] = meta["encoder"]
                scores[name] = predict(z[name].astype(float), y, keys, held)
    targets = y[held]
    full = contrasts(scores, targets, keys[held], lengths[held])
    matched = contrasts(scores, targets, keys[held], lengths[held], matched=True)
    pooled = {
        k: {
            "auc": float(roc_auc_score(targets, s)),
            "ap": float(average_precision_score(targets, s)),
        }
        for k, s in scores.items()
    }
    return {
        "protocol": digest(PROTOCOL),
        "source": digest(Path(__file__)),
        "features": digest(Path(__file__).with_name("v6_coraa.py")),
        "weights": weights,
        "clips": len(targets),
        "positive": int(targets.sum()),
        "groups": len(set(keys[held])),
        "recordings_reused_by_official_split": len(set(keys[held]) & set(keys[~held])),
        "primary": full,
        "matched": matched,
        "pooled": pooled,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate()
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["primary"])
