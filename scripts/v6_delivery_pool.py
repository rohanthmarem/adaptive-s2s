import argparse
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

from scripts import v6_cache as cache
from scripts import v6_delivery_data as data
from scripts import v6_delivery_features as feats
from scripts import v6_delivery_probe as probe
from scripts import v6_prosem as ps

PLAN = data.receipt("pool_plan")
SPEC = ps.checked(PLAN, ps.digest(PLAN))
SOURCES = SPEC["sources"]
ARMS = tuple(name + "." + mode for name in SOURCES for mode in SPEC["models"])
ORDER = tuple(name + ".original" for name in probe.MODELS) + ARMS
ROOT = data.ROOT / "pool"
CONFIG = SPEC["classifier"]
TARGET = 2 * SPEC["primary"]["denominator"]


def reassign(y):
    if (
        y.ndim != 1
        or not y.size
        or y.dtype.kind not in "iu"
        or y.min() < 0
        or y.max() >= probe.K
        or len(y) % 2
    ):
        raise ValueError("Invalid training pairs")
    pairs = y.reshape(-1, 2)
    groups = defaultdict(list)
    for i, (a, b) in enumerate(pairs):
        if a == b:
            raise ValueError("Training pair must have different labels")
        groups[tuple(sorted((a, b)))].append(i)
    rng = np.random.default_rng(SPEC["random_seed"])
    result = pairs.copy()
    audit = {}
    for (a, b), indices in sorted(groups.items()):
        chosen = rng.permutation(indices)[: len(indices) // 2]
        result[chosen] = pairs[chosen, ::-1]
        audit[f"{a},{b}"] = {"pairs": len(indices), "swaps": len(chosen)}
    return result.ravel(), audit


def select(train, y, development, answers):
    probe.check(train, y)
    probe.check(development, answers)
    d = train.shape[1]
    if development.shape[1] != d or len(np.unique(y)) != probe.K:
        raise ValueError("Changed dimension or absent training class")
    train = train.astype(np.float64)
    mean = train.mean(0)
    scale = np.maximum(train.std(0), 1e-5)
    standardized = (train - mean) / scale
    dev = (development - mean) / scale
    scores = []
    models = {}
    for l2 in CONFIG["l2"]:
        w, b = probe.fit(standardized, y, l2 * d)
        models[l2] = (w, b)
        logits = dev @ w + b
        for t in CONFIG["temperatures"]:
            loss = -log_softmax(logits / t, axis=1)[np.arange(len(answers)), answers].mean()
            if not np.isfinite(loss):
                raise ValueError("Non-finite development loss")
            scores.append({"l2": l2, "temperature": t, "nll": float(loss)})
    index = probe.best(scores)
    selected = scores[index]
    weights, bias = models[selected["l2"]]
    model = {
        "mean": mean,
        "scale": scale,
        "weights": weights,
        "bias": bias,
        "temperature": np.array(selected["temperature"], np.float64),
    }
    return model, {"grid": scores, "selected": index, "dimension": d}


def hidden(network, raw, expected):
    from scripts import v6_listener_predict as prior

    net, calibration = network
    batches = []

    def observe(module, args, result):
        batches.append(result[2].detach().cpu().numpy().copy())

    with net.register_forward_hook(observe):
        heads = prior.forecast(net, calibration, raw, batch_size=SPEC["batch"])
    check = np.column_stack((heads["listener"], heads["actor"]))
    if check.shape != expected.shape or not np.allclose(
        check, expected, atol=SPEC["head_replay_max_abs"], rtol=0
    ):
        raise ValueError("Length order or encoder replay differs from original study")
    values = np.concatenate(batches)
    if (
        values.ndim != 2
        or not values.size
        or len(values) != len(expected)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Incomplete hidden representations")
    order = np.argsort(raw["ticks"], kind="stable")
    result = np.empty_like(values)
    result[order] = values
    return result


def stamp(stage):
    if stage not in ("development", "test"):
        raise ValueError("Unknown extraction phase")
    if SOURCES != probe.MODELS[1:] or ps.committed(data.DESIGN) != SPEC["design_sha256"]:
        raise ValueError("Delivery study changed")
    value = {
        "plan": ps.committed(PLAN),
        "code": ps.committed(Path("scripts/v6_delivery_pool.py")),
        "original": probe.settings(stage),
        "posteriors": ps.committed(data.receipt("posteriors")),
    }
    if stage == "test":
        need_trained()
        value["trained"] = ps.committed(data.receipt("pool_dev"))
    return value


def path(name, part):
    if name not in SOURCES or part not in (*data.PARTS, "test"):
        raise ValueError("Unregistered speech input")
    return ROOT / "features" / name / (part + ".npz")


def identity(stamp, name, part):
    return {
        "name": name,
        "part": part,
        "inputs": stamp,
        "reference": ps.digest(probe.feature_path(name, part)),
    }


def measure(stage, seconds):
    import torch

    if seconds <= 0 or not math.isfinite(seconds):
        raise ValueError("A finite positive duration is required")
    torch.set_num_threads(1)
    start = time.monotonic()
    evidence = stamp(stage)
    for name in SOURCES:
        network = None
        for part in probe.parts(stage):
            target = path(name, part)
            key = identity(evidence, name, part)
            if cache.cached(target, key):
                continue
            if data.receipt("pool_posteriors" if stage == "test" else "pool_dev").exists():
                raise ValueError("Missing or changed frozen features")
            if time.monotonic() - start >= seconds:
                return
            if network is None:
                network = probe.restore(name)
            raw = feats.load_raw(feats.part_path(part), feats.panel(part))
            reference = probe.vectors(name, part, evidence["original"])
            x = hidden(network, raw, reference)
            del raw
            cache.save(target, key, {"hidden": x})
            print(name, part, x.shape, round(time.monotonic() - start, 2), flush=True)


def load_features(name, part, evidence):
    target = path(name, part)
    if not cache.cached(target, identity(evidence, name, part)):
        raise ValueError("Missing or outdated hidden features")
    with np.load(target, allow_pickle=False) as saved:
        if set(saved.files) != {"hidden"}:
            raise ValueError("Unexpected data with hidden features")
        x = saved["hidden"]
    reference = probe.vectors(name, part, evidence["original"])
    if (
        x.ndim != 2
        or not x.size
        or len(x) != len(reference)
        or x.dtype != np.float32
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid hidden array")
    return x, reference


def readout(mode, x, labels):
    if mode == "label_head":
        return x[1], labels
    if mode == "pooled":
        return x[0], labels
    if mode == "reassigned":
        return x[0], None if labels is None else reassign(labels)[0]
    raise ValueError("Unknown hidden readout")


def model_path(name):
    if name not in ARMS:
        raise ValueError("Unknown classifier")
    return ROOT / "models" / (name + ".npz")


def train():
    evidence = stamp("development")
    y, answers = [probe.targets(k, feats.panel(k)) for k in data.PARTS]
    _, control = reassign(y)
    if len(y) != 2250 or len(answers) != 460:
        raise ValueError("Training or development denominator changed")
    runs = {}
    for source in SOURCES:
        train_x, dev_x = [load_features(source, k, evidence) for k in data.PARTS]
        inputs = {k: ps.digest(path(source, k)) for k in data.PARTS}
        for mode in SPEC["models"]:
            name = source + "." + mode
            x, labels = readout(mode, train_x, y)
            validation, _ = readout(mode, dev_x, None)
            model, selection = select(x, labels, validation, answers)
            output = model_path(name)
            sha = feats.publish(output, model)
            saved = probe.read_arrays(output, sha)
            q = probe.probabilities(saved, validation)
            result = probe.report(answers, q)
            if not np.array_equal(q, probe.probabilities(model, validation)) or not math.isclose(
                result["nll"], selection["grid"][selection["selected"]]["nll"], abs_tol=1e-9
            ):
                raise ValueError("Selected classifier does not reproduce")
            runs[name] = selection | {"sha256": sha, "validation": result, "features": inputs}
            print(
                name,
                selection["dimension"],
                round(result["accuracy"], 5),
                round(result["nll"], 5),
                flush=True,
            )
    data.seal(
        "pool_dev",
        {
            "provenance": evidence,
            "control": control,
            "training": len(y),
            "development": len(answers),
            "runs": runs,
        },
    )


def need_trained():
    lock = data.read("pool_dev")
    if (
        lock["provenance"] != stamp("development")
        or set(lock["runs"]) != set(ARMS)
        or lock["training"] != 2250
        or lock["development"] != 460
    ):
        raise ValueError("Fitted classifier set changed")
    return lock["runs"]


def classifier(name, runs):
    record = runs[name]
    grid = record["grid"]
    schedule = [(p, t) for p in CONFIG["l2"] for t in CONFIG["temperatures"]]
    values = probe.read_arrays(model_path(name), record["sha256"])
    if (
        [(g["l2"], g["temperature"]) for g in grid] != schedule
        or any(not math.isfinite(g["nll"]) or g["nll"] < 0 for g in grid)
        or record["selected"] != probe.best(grid)
        or float(values["temperature"]) != grid[record["selected"]]["temperature"]
        or values["weights"].shape != (record["dimension"], probe.K)
    ):
        raise ValueError("Invalid selected calibration")
    return values


def validate(results):
    if set(results) != set(ORDER) or any(
        q.shape != (TARGET, probe.K)
        or not np.isfinite(q).all()
        or q.min() < 0
        or not np.allclose(q.sum(1), 1.0, atol=1e-8, rtol=0)
        for q in results.values()
    ):
        raise ValueError("Missing or malformed probabilities")


def predict():
    evidence = stamp("test")
    fitted = need_trained()
    values = {name + ".original": q for name, q in probe.posteriors().items()}
    inputs = {}
    for source in SOURCES:
        test = load_features(source, "test", evidence)
        inputs[source] = ps.digest(path(source, "test"))
        for mode in SPEC["models"]:
            name = source + "." + mode
            x, _ = readout(mode, test, None)
            values[name] = probe.probabilities(classifier(name, fitted), x)
    validate(values)
    sha = feats.publish(ROOT / "probabilities.npz", values)
    data.seal(
        "pool_posteriors",
        {
            "provenance": evidence,
            "rows": TARGET,
            "features": inputs,
            "sha256": sha,
            "arms": list(ORDER),
        },
    )


def posteriors():
    lock = data.read("pool_posteriors")
    if lock["provenance"] != stamp("test") or lock["rows"] != TARGET or lock["arms"] != list(ORDER):
        raise ValueError("Prior speech capture changed")
    results = probe.read_arrays(ROOT / "probabilities.npz", lock["sha256"])
    validate(results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("development", "test", "fit", "predict"))
    parser.add_argument("--seconds", type=float, default=300)
    args = parser.parse_args()
    if args.stage == "fit":
        train()
    elif args.stage == "predict":
        predict()
    else:
        measure(args.stage, args.seconds)
