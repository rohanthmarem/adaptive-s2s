import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts import v6_cafe as cafe
from scripts import v6_language_data as data
from scripts import v6_language_score as metrics
from scripts.v6_cache import cached, digest, save
from scripts.v6_prosem import committed, write_json

LOCK = cafe.PLAN.with_name("cafe_predictions.json")
RESULT = cafe.PLAN.with_name("cafe_test.json")
DESIGN = cafe.SPEC["category"]
STATS = cafe.SPEC["inference"]
SEEDS = data.SPEC["folds"]["seeds"]
ARMS = cafe.SPEC["arms"]
RANK = cafe.RANK


def describe(bank):
    values = bank["states"]
    sizes = bank["lengths"]
    if (
        sizes.ndim != 1
        or sizes.dtype.kind not in "iu"
        or values.ndim != 2
        or not len(sizes)
        or sizes.min() < 1
        or sizes.sum() != len(values)
    ):
        raise ValueError("Invalid acoustic traces")
    result = []
    for seq in np.split(values, np.cumsum(sizes)[:-1]):
        x = seq.astype(np.float64)
        result.append(np.concatenate((x.mean(0), x.std(0))))
    return np.stack(result)


def rank(weak, strong, train, held):
    if (
        weak.shape != strong.shape
        or weak.ndim != 2
        or any(
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or not len(ids)
            or ids.min() < 0
            or ids.max() >= len(weak)
            for ids in (train, held)
        )
        or len(np.unique(np.r_[train, held])) != len(train) + len(held)
        or not (np.isfinite(weak).all() and np.isfinite(strong).all())
    ):
        raise ValueError("Invalid or overlapping rank inputs")
    scale = np.maximum(np.vstack((weak[train], strong[train])).std(0), RANK["floor"])
    delta = (strong - weak) / scale
    x = delta[train]
    kernel = x @ x.T
    penalty = RANK["ridge_fraction_mean_kernel_diagonal"] * kernel.trace() / len(train)
    if penalty == 0:
        return np.zeros(len(held))
    kernel.flat[:: len(train) + 1] += penalty
    weights = x.T @ np.linalg.solve(kernel, np.ones(len(train)))
    return delta[held] @ weights


def margins(arm, method, path):
    left, right = cafe.pairs()
    with np.load(path) as bank:
        x = describe(bank)
    if len(x) != cafe.SOURCE["clips"]:
        raise ValueError("Missing CaFE recordings")
    if arm == "duration_rms" and method == "leveled":
        x = x[:, :1]
    out = np.full(len(left), np.nan)
    for train, held in cafe.cuts():
        if np.isfinite(out[held]).any():
            raise ValueError("Repeated pair in held fold")
        out[held] = rank(x[left], x[right], train, held)
    if not np.isfinite(out).all():
        raise ValueError("Partial or invalid intensity margins")
    return {"margin": out}


def labels():
    return np.array([(r.actor, cafe.LABELS.index(r.emotion)) for r in cafe.design()]).T


def category(path, mode, seed):
    import torch

    from scripts import v6_language_fit as fit

    actors, y = labels()
    bank = fit.load_frames(path)
    torch.set_num_threads(1)
    torch.manual_seed(fit.RECIPE["init"])
    rng = torch.Generator().manual_seed(fit.RECIPE["init"])
    y = torch.as_tensor(y)
    outputs, held, selects = [], [], []
    for split in data.folds(actors, seed, mode):
        epoch, best, probs = fit.train(bank, y, split, DESIGN["classes"], rng)
        outputs.append(probs.numpy())
        held.append(split[2])
        selects.append((epoch, best, len(split[1]), len(split[2])))
    return {
        "held": np.concatenate(held),
        "fit": np.array(selects),
        "probs": np.concatenate(outputs),
    }


def specs(arm):
    info = cafe.arm_source(arm) | {"probe": committed(Path("scripts/v6_cafe_probe.py"))}
    folder = cafe.ROOT / "predictions" / arm
    for method in cafe.METHODS:
        path = cafe.verified(arm, method)
        ext = info | {"method": method, "features": digest(path)}
        yield folder / (method + ".npz"), path, ext | {"mode": "rank"}
        if method == DESIGN["audio"]:
            for mode in DESIGN["modes"]:
                for seed in SEEDS:
                    name = folder / f"{mode}_{seed}.npz"
                    yield name, path, ext | {"mode": mode, "seed": seed}


def run(arm, seconds):
    start = time.monotonic()
    for name, path, stamp in specs(arm):
        if cached(name, stamp):
            continue
        if time.monotonic() - start >= seconds:
            return
        if stamp["mode"] == "rank":
            payload = margins(arm, stamp["method"], path)
        else:
            payload = category(path, stamp["mode"], stamp["seed"])
        save(name, stamp, payload)
        print(arm, name.stem, round(time.monotonic() - start, 2), flush=True)


def receipts():
    actors, _ = labels()
    outputs = {}
    for arm in ARMS:
        outputs[arm] = {}
        for name, _, stamp in specs(arm):
            if not cached(name, stamp):
                raise ValueError(f"Missing or changed predictions for {name}")
            with np.load(name) as z:
                if stamp["mode"] == "rank":
                    if (
                        z["margin"].shape != (cafe.SOURCE["pairs"],)
                        or not np.isfinite(z["margin"]).all()
                    ):
                        raise ValueError("Bad rank shape or values")
                else:
                    cuts = list(data.folds(actors, stamp["seed"], stamp["mode"]))
                    metrics.check(z, cuts, DESIGN["classes"])
            outputs[arm][name.stem] = digest(name.with_suffix(".json"))
    return {"plan": committed(cafe.PLAN), "inputs": committed(cafe.INPUTS), "outputs": outputs}


def credit(scores):
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Invalid rank prediction")
    return np.where(np.abs(scores) <= RANK["tie"], 0.5, scores > 0)


def class_scores(y, actors, predictions):
    if predictions.ndim != 2 or predictions.shape[1:] != y.shape:
        raise ValueError("Expected a complete matrix of out-of-fold categories")
    scores = [metrics.stats(y, z, actors) for z in predictions]
    average = {key: float(np.mean([s[key] for s in scores])) for key in scores[0]}
    return average, (predictions == y).mean(0)


def interval(values):
    return np.quantile(values, STATS["ci"]).tolist()


def crossed(gain, actors, scripts):
    rows, a = np.unique(actors, return_inverse=True)
    cols, s = np.unique(scripts, return_inverse=True)
    count = np.zeros((len(rows), len(cols)))
    total = np.zeros_like(count)
    np.add.at(count, (a, s), 1)
    np.add.at(total, (a, s), gain)
    if count.min() < 1 or count.min() != count.max():
        raise ValueError("Expected a balanced actor by sentence grid")
    rng = np.random.default_rng(STATS["seed"])
    i = rng.integers(len(rows), size=(STATS["draws"], len(rows), 1))
    j = rng.integers(len(cols), size=(STATS["draws"], 1, len(cols)))
    return interval((total / count)[i, j].mean((1, 2)))


def paired(gain, actors, scripts=None):
    means = np.array([gain[actors == a].mean() for a in np.unique(actors)])
    rng = np.random.default_rng(STATS["seed"])
    samples = rng.choice(means, size=(STATS["draws"], len(means)))
    report = {
        "delta": float(gain.mean()),
        "ci": interval(samples.mean(1)),
        "wins": int((means > 1e-9).sum()),
        "losses": int((means < -1e-9).sum()),
    }
    if scripts is not None:
        report["crossed_ci"] = crossed(gain, actors, scripts)
    return report


def contrasts(hits, actors, scripts=None):
    encoders = ("wide", "continued", "joint", "guided_medium232")
    controls = ("v5", "emotion2vec_base", "causal42", "duration_rms")
    return {
        f"{test}_minus_{base}": paired(hits[test] - hits[base], actors, scripts)
        for test in encoders
        for base in (encoders[1:] + controls if test == "wide" else controls)
    }


def summarize():
    if json.loads(LOCK.read_bytes()) != receipts():
        raise ValueError("Sealed predictions do not match the eval inputs")
    result = {"lock": committed(LOCK), "instructed_intensity": {}, "category": {}}
    actors, y = labels()
    left, right = cafe.pairs()
    scripts = np.array([r.script for r in cafe.design()])[left]
    folder = cafe.ROOT / "predictions"
    for method in cafe.METHODS:
        hits, summary = {}, {}
        for arm in ARMS:
            with np.load(folder / arm / (method + ".npz")) as z:
                hits[arm] = h = credit(z["margin"])
            summary[arm] = {
                "accuracy": float(h.mean()),
                "wins": int((h == 1).sum()),
                "ties": int((h == 0.5).sum()),
                "emotions": {
                    cafe.LABELS[e]: float(h[y[left] == e].mean()) for e in np.unique(y[left])
                },
            }
        result["instructed_intensity"][method] = {
            "arms": summary,
            "contrasts": contrasts(hits, actors[left], scripts),
        }
    with np.load(cafe.verified("duration_rms", "recorded")) as z:
        rms = z["states"][:, 1].astype("d")
        result["recorded_louder"] = float(credit(rms[right] - rms[left]).mean())
    for mode in DESIGN["modes"]:
        hits, summary = {}, {}
        for arm in ARMS:
            predictions = []
            for seed in SEEDS:
                with np.load(folder / arm / f"{mode}_{seed}.npz") as z:
                    predictions.append(z["probs"][np.argsort(z["held"])].argmax(1))
            summary[arm], hits[arm] = class_scores(y, actors, np.stack(predictions))
        result["category"][mode] = {"arms": summary, "contrasts": contrasts(hits, actors)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "score", *ARMS])
    parser.add_argument("--seconds", type=float, default=86400)
    args = parser.parse_args()
    if any(digest(Path(k)) != v for k, v in cafe.SPEC["fixed_files"].items()):
        raise ValueError("Changed multilingual protocol")
    if args.action == "freeze":
        write_json(LOCK, receipts())
    elif args.action == "score":
        write_json(RESULT, summarize())
    else:
        run(args.action, args.seconds)
