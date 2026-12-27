import argparse
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

from scripts import v6_exits_report as exits
from scripts import v6_subesco as corpus
from scripts.v6_cache import cached, digest, save
from scripts.v6_italian_predict import seven
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

CONTROLS = tuple(corpus.SPEC["controls"])
BANK = corpus.ROOT / "predictions"
REFERENCE = "reference"
PRIOR = exits.prior
STUDIES = (*exits.run.SPEC["studies"], REFERENCE)


def summaries(frames, ticks):
    if (
        ticks.ndim != 1
        or not len(ticks)
        or ticks.min() < 1
        or ticks.dtype.kind not in "iu"
        or frames.shape != (int(ticks.sum()) * 4, 42)
        or not np.isfinite(frames).all()
    ):
        raise ValueError("Bad duration, level or pitch features")

    def stats(v):
        return (v.mean(), v.std(), v.min(), v.max()) if v.size else (0, 0, 0, 0)

    result = np.empty((len(ticks), 9), dtype=np.float64)
    for i, x in enumerate(np.split(frames, np.cumsum(ticks[:-1]) * 4)):
        pitch = x[x[:, 36] > 0, 33].astype(float)
        level = np.power(10.0, x[:, 32].astype(float) * 0.6)
        result[i] = [ticks[i], *stats(pitch), *stats(level)]
    return result


def marginal(votes):
    if (
        votes.ndim != 2
        or votes.shape[1] != 8
        or not np.isfinite(votes).all()
        or votes.min() < 0
        or not np.allclose(votes.sum(1), 1, atol=5e-4)
    ):
        raise ValueError("Expected normalized listener targets")
    p = votes[:, [0, 1, 2, 3, 4, 5, 7]].astype(np.float64)
    p[:, 4] += votes[:, 6]
    return p / p.sum(1, keepdims=True)


def fit(x, p, weights):
    if (
        x.ndim != 2
        or not len(x)
        or p.shape != (len(x), 7)
        or weights.shape != (len(x),)
        or weights.min() <= 0
        or not np.isclose(weights.sum(), 1)
        or not np.allclose(p.sum(1), 1)
        or p.min() < 0
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid training data or domain weights")
    center = weights @ x
    scale = np.sqrt(weights @ (x - center) ** 2)
    scale[scale < 1e-8] = 1

    def design(z):
        return np.column_stack(((z - center) / scale, np.ones(len(z))))

    data = design(x)

    def objective(theta):
        w = theta.reshape(data.shape[1], 7)
        lp = log_softmax(data @ w, axis=1)
        penalty = 0.001
        loss = -weights @ (p * lp).sum(1) + 0.5 * penalty * np.square(w[:-1]).sum()
        gradient = data.T @ ((np.exp(lp) - p) * weights[:, None])
        gradient[:-1] += penalty * w[:-1]
        return float(loss), gradient.ravel()

    result = minimize(
        objective,
        np.zeros(data.shape[1] * 7),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 1000, "gtol": 1e-9, "ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Acoustic baseline failed to converge")
    return lambda z: design(z) @ result.x.reshape(data.shape[1], 7)


def baselines():
    grow = exits.run.growth
    examples, _ = grow.examples()
    selected = examples["train"]
    ticks = examples["ticks"]
    frames = examples["frames"][np.repeat(selected, ticks * 4)]
    x = summaries(frames.astype(np.float32) / grow.SCHEMA["scale"], ticks[selected])
    p = marginal(examples["votes"][selected])
    weights = grow.fit.masses(examples["classes"][selected])
    linear = fit(x, p, weights)
    prior = np.log(weights @ p)
    if not np.isfinite(prior).all():
        raise ValueError("Missing training outcome")

    def predict(raw):
        features = summaries(raw["frames"], raw["ticks"])
        y = linear(features)
        u = np.zeros_like(y)
        return {
            key: {"actor": item, "listener": item}
            for key, item in zip(CONTROLS, (u, u + prior, y), strict=True)
        }

    return predict


def reduce(outputs, n):
    PRIOR.validate(outputs, n)
    return {k: seven(v) for k, v in outputs.items()}


def families(group):
    if group == REFERENCE:
        models = {k: [k] for k in PRIOR.names() if k == PRIOR.BASE or k.startswith("mixed.")}
        return {"acoustic": list(CONTROLS), **models}
    return {k: [exits.expanded(k, d) for d in exits.DEPTHS] for k in exits.run.names(group)}


def predict_one(name, group, root, runs):
    if group == REFERENCE:
        if name == "acoustic":
            return baselines()
        state = PRIOR.snapshot(root, name, runs)
        model = PRIOR.train.fit.network(state).eval()
        calibration = state["calibration"]
        return lambda raw: {
            name: reduce(PRIOR.forecast(model, calibration, raw), len(raw["ticks"]))
        }

    model, calibration = exits.load(root, name, runs[name])

    def by_layer(raw):
        return {
            exits.expanded(name, d): reduce(p, len(raw["ticks"]))
            for d, p in exits.forecast(model, calibration, raw).items()
        }

    return by_layer


def sources(group):
    if group == REFERENCE:
        root, _, runs = PRIOR.manifest()
        return root, runs
    return exits.sources(group)


def deps(group):
    growth = exits.run.growth
    lock = growth.DEV if group == REFERENCE else exits.run.lock(group)
    committed(lock)
    files = [
        corpus.INPUTS,
        corpus.PLAN,
        lock,
        Path(__file__),
        Path(PRIOR.__file__),
        Path(exits.__file__),
        Path(exits.run.__file__),
        Path(growth.__file__),
        Path(growth.fit.__file__),
        Path("scripts/v6_evaluate.py"),
        Path("scripts/v6_italian_predict.py"),
        Path("src/adaptive_s2s/affect_exits.py"),
        Path("src/adaptive_s2s/affect_depth.py"),
        Path("src/adaptive_s2s/streaming_affect.py"),
        Path("src/adaptive_s2s/wider_affect.py"),
    ]
    return {str(path): digest(path) for path in files}


def destination(folder, stamp, block):
    return folder / block["file"], dict(stamp, block=block["sha"])


def pack(names, predicted, n):
    if set(names) != set(predicted):
        raise ValueError("Missing model predictions")
    result = {}
    for name, values in predicted.items():
        if set(values) != {"listener", "actor"}:
            raise ValueError("Missing actor or listener scores")
        for head, x in values.items():
            if x.shape != (n, 7) or x.dtype.kind != "f" or not np.isfinite(x).all():
                raise ValueError("Missing or invalid recording scores")
            result[name + "." + head] = x
    return result


def unpack(names, arrays, n):
    result = {key: {k: arrays[key + "." + k] for k in ("actor", "listener")} for key in names}
    if set(pack(names, result, n)) != set(arrays):
        raise ValueError("Changed prediction fields")
    return result


def task(name, branches, source):
    return BANK / name, {"model": name, "outputs": branches, "files": source}


def predict(group, seconds):
    if corpus.ARCHIVE_LOCK.exists():
        raise ValueError("Refusing to modify sealed predictions")
    start = time.monotonic()
    _, blocks = corpus.manifest()
    root, runs = sources(group)
    files = deps(group)
    for name, branches in families(group).items():
        folder, identity = task(name, branches, files)
        worker = None
        for i, block in enumerate(blocks):
            path, stamp = destination(folder, identity, block)
            if cached(path, stamp):
                continue
            if time.monotonic() - start >= seconds:
                return
            if worker is None:
                worker = predict_one(name, group, root, runs)
            raw = next(corpus.banks([block]))
            values = pack(branches, worker(raw), block["n"])
            save(path, stamp, values)
            if (i + 1) % 10 == 0:
                print(name, i + 1, len(blocks), round(time.monotonic() - start, 1), flush=True)
        del worker
    if files != deps(group):
        raise ValueError("Prediction code changed during capture")


def inventory():
    names, blocks = corpus.manifest()
    inputs = {}
    out = {}
    for group in STUDIES:
        sources(group)
        inputs[group] = deps(group)
        for name, branches in families(group).items():
            folder, identity = task(name, branches, inputs[group])
            joined = {}
            for block in blocks:
                path, stamp = destination(folder, identity, block)
                if not cached(path, stamp):
                    raise ValueError(f"Incomplete or changed SUBESCO predictions for {name}")
                with np.load(path, allow_pickle=False) as z:
                    unpack(branches, z, block["n"])
                    for key in z.files:
                        joined.setdefault(key, []).append(z[key])
            values = unpack(branches, {k: np.concatenate(v) for k, v in joined.items()}, len(names))
            for branch, item in values.items():
                target = BANK / (branch + ".npz")
                if branch in out:
                    raise ValueError("Repeated forecast")
                save(target, identity, item)
                out[branch] = digest(target)
    return {"inputs": digest(corpus.INPUTS), "models": out, "size": len(names), "code": inputs}


def verified():
    record = committed(corpus.ARCHIVE_LOCK)
    keys = [
        branch
        for group in STUDIES
        for group_names in families(group).values()
        for branch in group_names
    ]
    if (
        set(keys) != set(record["models"])
        or len(keys) != len(record["models"])
        or record["size"] != corpus.SPEC["size"]
        or record["inputs"] != digest(corpus.INPUTS)
        or record["code"] != {group: deps(group) for group in STUDIES}
    ):
        raise ValueError("Incomplete SUBESCO model panel")
    for name, sha in record["models"].items():
        if digest(BANK / (name + ".npz")) != sha:
            raise ValueError("Sealed predictions modified")
    return record


if __name__ == "__main__":
    import torch

    cli = argparse.ArgumentParser()
    cli.add_argument("group", choices=[*STUDIES, "freeze"])
    cli.add_argument("--seconds", type=float, default=86400)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.group == "freeze":
        if corpus.ARCHIVE_LOCK.exists():
            result = verified()
        else:
            result = inventory()
            write_once(corpus.ARCHIVE_LOCK, result)
        print(len(result["models"]), result["size"])
    else:
        predict(args.group, args.seconds)
