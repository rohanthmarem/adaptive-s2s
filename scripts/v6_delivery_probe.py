import argparse
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from scripts import v6_cache as cache
from scripts import v6_delivery_data as data
from scripts import v6_delivery_features as feats
from scripts import v6_delivery_source as src
from scripts import v6_prosem as ps

CONFIG = data.PLAN["recognition"]
MODELS = CONFIG["models"]
NAMES = data.TABLE["posterior_order"]
K = len(NAMES)
FILES = (
    "scripts/v6_delivery_probe.py",
    "scripts/v6_listener_predict.py",
    "scripts/v6_adaptation_score.py",
    "scripts/v6_subesco_predict.py",
    "scripts/v6_evaluate.py",
    "scripts/v6_cache.py",
    "src/adaptive_s2s/affect_runtime.py",
    "src/adaptive_s2s/streaming_affect.py",
)


def objective(theta, x, y, penalty):
    w = theta[:-K].reshape(-1, K)
    scores = x @ w + theta[-K:]
    logp = log_softmax(scores, axis=1)
    loss = -logp[np.arange(len(y)), y].mean() + 0.5 * penalty * np.sum(w * w)
    delta = np.exp(logp)
    delta[np.arange(len(y)), y] -= 1.0
    delta /= len(y)
    return loss, np.concatenate([(x.T @ delta + penalty * w).ravel(), delta.sum(0)])


def check(x, y):
    if (
        x.ndim != 2
        or not x.size
        or not np.isfinite(x).all()
        or y.dtype.kind not in "iu"
        or y.shape != (len(x),)
        or y.min() < 0
        or y.max() >= K
    ):
        raise ValueError("Invalid requested delivery features or labels")


def fit(x, y, penalty):
    size = (x.shape[1] + 1) * K
    result = minimize(
        objective,
        np.zeros(size),
        args=(x, y, penalty),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not result.success or not np.isfinite(result.x).all() or not np.isfinite(result.fun):
        raise ValueError("Delivery classifier failed to converge")
    return result.x[:-K].reshape(-1, K), result.x[-K:]


def best(grid):
    return min(
        range(len(grid)), key=lambda i: (grid[i]["nll"], grid[i]["l2"], grid[i]["temperature"])
    )


def select(train, y, dev, answer):
    check(train, y)
    check(dev, answer)
    if train.shape[1] != dev.shape[1] or len(np.unique(y)) != K:
        raise ValueError("Changed feature width or missing requested class")
    train = train.astype(np.float64)
    mean = train.mean(0)
    scale = np.maximum(train.std(0), 1e-5)
    grid = []
    fits = {}
    for penalty in CONFIG["l2"]:
        w, b = fit((train - mean) / scale, y, penalty)
        fits[penalty] = (w, b)
        logits = ((dev - mean) / scale) @ w + b
        for temperature in CONFIG["temperatures"]:
            logp = log_softmax(logits / temperature, axis=1)
            nll = -logp[np.arange(len(answer)), answer].mean()
            grid.append({"nll": float(nll), "temperature": temperature, "l2": penalty})
    selected = best(grid)
    w, b = fits[grid[selected]["l2"]]
    model = {
        "mean": mean,
        "scale": scale,
        "weights": w,
        "bias": b,
        "temperature": np.array(grid[selected]["temperature"], dtype=np.float64),
    }
    return model, {"grid": grid, "selected": selected}


def probabilities(model, x):
    d = x.shape[-1]
    required = {"mean": (d,), "scale": (d,), "weights": (d, K), "bias": (K,), "temperature": ()}
    if (
        x.ndim != 2
        or not x.size
        or not np.isfinite(x).all()
        or set(model) != set(required)
        or any(
            model[key].shape != shape or not np.isfinite(model[key]).all()
            for key, shape in required.items()
        )
        or np.any(model["scale"] < 1e-5)
        or float(model["temperature"]) not in CONFIG["temperatures"]
    ):
        raise ValueError("Corrupt delivery classifier")
    score = ((x - model["mean"]) / model["scale"]) @ model["weights"] + model["bias"]
    result = softmax(score / float(model["temperature"]), axis=1)
    if not np.isfinite(result).all() or not np.allclose(result.sum(1), 1.0):
        raise ValueError("Invalid probability mass")
    return result


def targets(part, meta):
    if part not in data.PARTS:
        raise ValueError("Test target access is prohibited here")
    pairs = src.pairs(src.read_index(), src.DATA["totals"])[part]
    selected = feats.align(pairs, meta)
    return np.array([NAMES.index(row["delivery"]) for pair in selected for row in pair])


def restore(name):
    if name == MODELS[0]:
        return None
    import torch

    from scripts import v6_listener_predict as prior

    if name in MODELS[1:4]:
        root, _, runs = prior.manifest()
        state = prior.snapshot(root, name, runs)
        network = prior.train.fit.network(state).requires_grad_(False).eval()
    elif name in MODELS[4:]:
        from adaptive_s2s.affect_runtime import load_model
        from scripts import v6_adaptation_score as larger

        parent, mode, seed = name.split(".")
        path = larger.pinned(parent, mode, int(seed))
        state = torch.load(path, map_location="cpu", weights_only=True)
        network = load_model(state)
    else:
        raise ValueError("Unknown frozen encoder")
    return network, state["calibration"]


def features(name, raw, network):
    if name not in MODELS or set(raw) != {"frames", "ticks"}:
        raise ValueError("Expected only audio recordings and lengths")
    if name == MODELS[0]:
        from scripts.v6_subesco_predict import summaries

        return summaries(raw["frames"], raw["ticks"])
    from scripts.v6_listener_predict import forecast

    net, calibration = network
    pred = forecast(net, calibration, raw, batch_size=12)
    return np.column_stack((pred["listener"], pred["actor"])).astype(np.float64)


def provenance():
    from scripts import v6_adaptation_score as larger
    from scripts import v6_listener_predict as prior

    return (
        feats.dependencies()
        | data.pins(FILES)
        | {str(lock): ps.committed(lock) for lock in (prior.train.DEV, larger.DEV, data.DESIGN)}
    )


def feature_path(name, part):
    if part not in src.PARTS or name not in MODELS:
        raise ValueError("Unregistered feature request")
    return data.ROOT / "features" / name / (part + ".npz")


def parts(stage):
    return ("test",) if stage == "test" else data.PARTS


def settings(stage):
    locks = ["probes", "tables", "acoustics"] if stage == "test" else ["frames"]
    return {"code": provenance(), "locks": {k: ps.committed(data.receipt(k)) for k in locks}}


def key(stamp, name, part):
    return {"name": name, "part": part, "inputs": stamp}


def vectors(name, part, stamp):
    path = feature_path(name, part)
    if not cache.cached(path, key(stamp, name, part)):
        raise ValueError(f"Missing or stale features for {name} on {part}")
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != {"x"}:
            raise ValueError("Unexpected training target")
        x = arrays["x"]
    if (
        x.shape != (2 * feats.panel(part)["pairs"], 9 if name == MODELS[0] else 16)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Missing or malformed speech features")
    return x


def measure(stage, seconds):
    import torch

    torch.set_num_threads(1)
    start = time.monotonic()
    stamp = settings(stage)
    if stage == "test" and stamp["code"] != data.read("probes")["provenance"]["code"]:
        raise ValueError("Representation changed after development")
    for name in MODELS:
        network = None
        for part in parts(stage):
            path = feature_path(name, part)
            provenance_key = key(stamp, name, part)
            if cache.cached(path, provenance_key):
                continue
            if data.receipt("posteriors" if stage == "test" else "probes").exists():
                raise ValueError("Cannot change a frozen delivery representation")
            if time.monotonic() - start >= seconds:
                return
            if network is None:
                network = restore(name)
            raw = feats.load_raw(feats.part_path(part), feats.panel(part))
            x = features(name, raw, network)
            del raw
            cache.save(path, provenance_key, {"x": x})
            print("features", name, part, x.shape, round(time.monotonic() - start, 2), flush=True)


def read_arrays(path, sha):
    if ps.digest(path) != sha:
        raise ValueError("Saved posterior or classifier changed")
    with np.load(path, allow_pickle=False) as arrays:
        return {k: arrays[k] for k in arrays.files}


def report(y, q):
    return {
        "accuracy": float((q.argmax(1) == y).mean()),
        "nll": float(-np.log(q[np.arange(len(y)), y]).mean()),
        "brier": float(np.square(q - np.eye(K)[y]).sum(1).mean()),
    }


def model_path(name):
    if name not in MODELS:
        raise ValueError("Unknown delivery model")
    return data.ROOT / "probes" / (name + ".npz")


def train():
    stamp = settings("development")
    y, answers = [targets(k, feats.panel(k)) for k in data.PARTS]
    scores = {}
    for name in MODELS:
        train_x, dev = [vectors(name, k, stamp) for k in data.PARTS]
        model, info = select(train_x, y, dev, answers)
        path = model_path(name)
        sha = feats.publish(path, model)
        restored = read_arrays(path, sha)
        q = probabilities(restored, dev)
        if not np.array_equal(q, probabilities(model, dev)):
            raise ValueError("Restored probabilities changed")
        summary = report(answers, q)
        if not np.isclose(
            summary["nll"], info["grid"][info["selected"]]["nll"], atol=1e-9, rtol=1e-9
        ):
            raise ValueError("Validation loss disagrees with the selected classifier")
        scores[name] = dict(
            **info,
            validation=summary,
            sha256=sha,
            features={part: ps.digest(feature_path(name, part)) for part in data.PARTS},
        )
        print(name, summary, flush=True)
    data.seal("probes", {"provenance": stamp, "runs": scores})


def classifier(name, receipt):
    info = receipt["runs"][name]
    grid = info["grid"]
    expected = [(p, t) for p in CONFIG["l2"] for t in CONFIG["temperatures"]]
    if (
        [(v["l2"], v["temperature"]) for v in grid] != expected
        or best(grid) != info["selected"]
        or any(not np.isfinite(v["nll"]) or v["nll"] < 0 for v in grid)
    ):
        raise ValueError("Incomplete delivery calibration")
    model = read_arrays(model_path(name), info["sha256"])
    if float(model["temperature"]) != grid[info["selected"]]["temperature"]:
        raise ValueError("Wrong classifier temperature")
    return model


def posterior_path():
    return data.ROOT / "probes" / "posteriors.npz"


def predict():
    trained = data.read("probes")
    stamp = settings("test")
    if trained["provenance"] != settings("development") or set(trained["runs"]) != set(MODELS):
        raise ValueError("Delivery training provenance changed")
    results = {}
    for name in MODELS:
        model = classifier(name, trained)
        results[name] = probabilities(model, vectors(name, "test", stamp))
    sha = feats.publish(posterior_path(), results)
    data.seal(
        "posteriors",
        {
            "provenance": stamp,
            "features": {name: ps.digest(feature_path(name, "test")) for name in MODELS},
            "rows": len(results[MODELS[0]]),
            "sha256": sha,
        },
    )


def posteriors():
    record = data.read("posteriors")
    if record["rows"] != 2 * data.PLAN["primary"]["denominator"] or record[
        "provenance"
    ] != settings("test"):
        raise ValueError("Incorrect held split")
    results = read_arrays(posterior_path(), record["sha256"])
    if set(results) != set(MODELS) or any(
        q.shape != (record["rows"], K)
        or not np.isfinite(q).all()
        or q.min() < 0
        or not np.allclose(q.sum(1), 1, atol=1e-8, rtol=0)
        for q in results.values()
    ):
        raise ValueError("Invalid held posterior")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["development", "test", "fit", "predict"])
    parser.add_argument("--seconds", type=float, default=3600)
    args = parser.parse_args()
    if args.action == "fit":
        train()
    elif args.action == "predict":
        predict()
    else:
        measure(args.action, args.seconds)
