import argparse
import json
import math
from pathlib import Path

import numpy as np
import v6_pragsim as panel

PROTOCOL = panel.PROTOCOL.with_name("pragsim_controls_protocol.json")
CFG = json.loads(PROTOCOL.read_text())


def adjusted(y, x, condition, duration, weights):
    _, index = np.unique(condition, return_inverse=True)
    strata = np.eye(index.max() + 1)[index]
    data = np.column_stack((duration, y, x)).astype(float)
    means = (weights @ (strata[:, :, None] * data[:, None]).reshape(len(y), -1))
    means = means.reshape(len(weights), strata.shape[1], -1)
    mass = (weights @ strata)[:, :, None].clip(1)
    centered = means / mass

    def cross(start, end):
        return weights @ (data[:, start:end] * data) - (means[:, :, start:end] * centered).sum(1)

    variances = weights @ (data * data) - (means * centered).sum(1)
    d = cross(0, 1)
    slope = np.divide(d, d[:, :1], out=np.zeros_like(d), where=d[:, :1] > 1e-9)
    variances -= d * slope
    cov = cross(1, 2) - d[:, 1:2] * slope
    var = np.where(variances > 1e-9, variances, np.nan)
    return cov[:, 2:] / np.sqrt(var[:, 1:2] * var[:, 2:])


def fits(x, y, sessions, groups, methods):
    train = sessions == CFG["train"]
    human = methods != 6
    all_rows = panel.transfer(x, train, y, groups)
    subset = np.full(len(y), np.nan)
    subset[human] = panel.transfer(x[human], train[human], y[human], groups[human])
    return all_rows, subset


def shuffled(rows):
    strata = np.array([f'{r["session"]}:{r["method"]}:{r["reader"]}' for r in rows])
    return panel.permute(strata, np.array([r["seed"] for r in rows]))


def intervals(y, scores, groups, condition, duration):
    names = list(scores)
    x = np.column_stack(list(scores.values()))
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Missing outcomes in analysis population")
    clusters, indices = np.unique(groups, return_inverse=True)
    count = len(clusters)
    draws = CFG["inference"]["draws"]
    rng = np.random.default_rng(panel.CFG["seed"])
    weights = rng.multinomial(count, np.full(count, 1 / count), size=draws)
    samples = np.vstack([np.ones(count), weights])
    parts = [adjusted(y, x, condition, duration, sample[:, indices]) for sample in np.array_split(samples, 48)]
    values = np.concatenate(parts)
    remaining = values[1:][np.isfinite(values[1:]).all(1)]
    if len(remaining) < .9 * draws or not np.isfinite(values[0]).all():
        raise ValueError("Insufficient variation within condition")
    ref = names.index(CFG["reference"])
    limits = np.quantile(remaining, [.025, .975], axis=0)
    delta = np.quantile(remaining - remaining[:, [ref]], [.025, .975], axis=0)
    return {name: {"partial_r": float(values[0, i]), "ci95": limits[:, i].tolist(), "draws": len(remaining),
                   "vs_v5": float(values[0, i] - values[0, ref]), "vs_v5_ci95": delta[:, i].tolist()}
            for i, name in enumerate(names)}


def summaries(name, cached, keys, weights):
    if name == "frames":
        frames = np.split(cached["frames"], np.cumsum(cached["lengths"])[:-1])
        return np.stack([panel.summarize(x.reshape(-1, 4, x.shape[1]).mean(1)) for x in frames])
    expected = [panel.sha(panel.__file__), weights[name], panel.sha(panel.ROOT / "inputs.npz")]
    with np.load(panel.ROOT / f"{name}.npz") as arrays:
        if arrays["identity"].tolist() != expected or len(arrays["data"]) != len(keys):
            raise ValueError("Stale embedding cache")
        return arrays["data"]


def require_reproduction(base, expanded):
    if type(base) is not type(expanded):
        raise ValueError("Changed listener result type")
    if isinstance(base, dict):
        if not base.keys() <= expanded.keys():
            raise ValueError("Missing listener controls")
        for key, value in base.items():
            require_reproduction(value, expanded[key])
    elif isinstance(base, list):
        for a, b in zip(base, expanded, strict=True):
            require_reproduction(a, b)
    elif isinstance(base, float):
        if not math.isclose(base, expanded, rel_tol=0, abs_tol=1e-9):
            raise ValueError("Listener score changed")
    elif base != expanded:
        raise ValueError("Listener study changed")


def evaluate(extension=None):
    report = panel.PROTOCOL.with_name("pragsim.json")
    if panel.sha(report) != CFG["base"]:
        raise ValueError("Unrecognized base study")
    original = json.loads(report.read_text())
    systems = list(CFG["systems"])
    if extension is not None:
        expanded = json.loads(extension.read_text())
        require_reproduction(original, expanded)
        additional = sorted(expanded["encoders"].keys() - original["encoders"].keys())
        if not additional:
            raise ValueError("No additional encoders")
        original = expanded
        systems.extend(additional)
    weights = original["encoders"]
    rows = panel.panel()
    order = shuffled(rows)
    sessions = np.array([r["session"] for r in rows])
    methods = np.array([r["method"] for r in rows])
    ratings = np.array([r["rating"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    condition = np.array([f'{r["method"]}:{r["reader"]}' for r in rows])
    scores = {variant: {} for variant in CFG["measures"]}
    with np.load(panel.ROOT / "inputs.npz") as data:
        keys = data["ids"].tolist()
        if keys != panel.clips(rows) or str(data["protocol"]) != panel.sha(panel.PROTOCOL):
            raise ValueError("Unexpected listener data")
        index = {k: i for i, k in enumerate(keys)}
        a, b = (np.array([index[r[k]] for r in rows]) for k in ("seed", "other"))
        seconds = data["seconds"]
        duration = abs(np.log(seconds[a]) - np.log(seconds[b]))
        for name in systems:
            features = summaries(name, data, keys, weights)
            scores["cosine"][name] = same = panel.cosine(features[a, 0], features[b, 0])
            scores["uniform"][name] = panel.cosine(features[a, 4], features[b, 4])
            scores["shuffled"][name] = panel.cosine(features[a[order], 0], features[b, 0])
            d = abs(features[a, :4] - features[b, :4]).reshape(len(a), -1)
            controls = np.column_stack((duration, same, d))
            full, human = fits(controls, ratings, sessions, groups, methods)
            scores["ridge_train_all"][name], scores["ridge_train_human_only"][name] = full, human
    result = {"protocol": panel.sha(PROTOCOL), "code": panel.sha(__file__), "sessions": {}}
    if extension is not None:
        result.update(base=CFG["base"], extension=panel.sha(extension), additional=additional)
    for session in CFG["test"]:
        subset = sessions == session
        human = methods != 6
        s = result["sessions"][session] = {"human_rating": float(ratings[subset & human].mean()),
                                            "synthetic_rating": float(ratings[subset & ~human].mean())}
        s["human_indicator"] = panel.correlations(ratings[subset], human[subset, None], groups[subset], 0)[0]
        for field in ("vs_v5", "vs_v5_ci95"):
            del s["human_indicator"][field]
        for key, valid in CFG["indicators"].items():
            use = subset & np.isin(methods, valid)
            y, g = ratings[use], groups[use]
            block = s[key] = {"n": len(y), "sources": len(np.unique(g)), "strata": len(np.unique(condition[use]))}
            for variant, models in scores.items():
                x = {name: z[use] for name, z in models.items()}
                raw = panel.correlations(y, np.column_stack(list(x.values())), g, list(x).index(CFG["reference"]))
                stats = intervals(y, x, g, condition[use], duration[use])
                for name, unadjusted in zip(x, raw, strict=True):
                    stats[name]["unadjusted"] = unadjusted["pearson"]
                    if variant in ("cosine", "ridge_train_all") and key == "human":
                        metric = "cosine" if variant == "cosine" else "fit"
                        baseline = original["sessions"][session][metric]["human"]["models"][name]["pearson"]
                        if not np.isclose(unadjusted["pearson"], baseline, rtol=0, atol=1e-7):
                            raise ValueError("Original listener study did not replicate")
                block[variant] = stats
            print(session, key, {m: round(v["partial_r"], 3) for m, v in block["cosine"].items()})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--extension", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(evaluate(args.extension), indent=2, allow_nan=False) + "\n")
