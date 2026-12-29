import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts import v6_delivery_pool as prior
from scripts import v6_synthetic_voice_pool as pool
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

data = pool.data
probe = prior.probe
encoder = pool.encoder
BASE = encoder.legacy
FROZEN = encoder.transfer
HERE = Path("scripts/v6_synthetic_voice_fit.py")
DESIGN = json.loads(data.PLAN.read_bytes())
MODELS = DESIGN["models"] | {"reassigned": DESIGN["models"][DESIGN["primary"]]}
VIEWS = set().union(*MODELS.values())
RANK = DESIGN["bottleneck"]["rank"]
PRED = data.ROOT / "probabilities.npz"


def stack(features, name):
    if name not in MODELS:
        raise ValueError("Unknown classifier")
    blocks = []
    for key in MODELS[name]:
        x = features.get(key)
        if (
            x is None
            or x.ndim != 2
            or not len(x)
            or x.shape[1] != RANK
            or (blocks and len(x) != len(blocks[0]))
            or x.dtype != np.float32
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid aligned input")
        blocks.append(x)
    return np.concatenate(blocks, axis=1)


def validate(values, n):
    if (
        n < 2
        or n % 2
        or set(values) != set(MODELS)
        or any(
            q.dtype != np.float64
            or q.shape != (n, probe.K)
            or not np.isfinite(q).all()
            or q.min() < 0
            or q.max() > 1
            or not np.allclose(q.sum(1), 1, rtol=0, atol=1e-10)
            for q in values.values()
        )
    ):
        raise ValueError("Invalid delivery probabilities")


def controls(values, n):
    validate(values, n)
    exchanged = values["gated"][np.arange(n) ^ 1]
    neutral = np.full_like(exchanged, 1 / probe.K)
    return values | {"exchanged": exchanged, "uniform": neutral}


def estimate(name, x, y, dev, answers):
    target = prior.reassign(y)[0] if name == "reassigned" else y
    return prior.select(stack(x, name), target, stack(dev, name), answers)


def design():
    plan = data.protocol()
    FROZEN.fit.design()
    if (
        plan != DESIGN
        or plan["primary"] != "gated"
        or probe.K != 5
        or RANK != 192
        or plan["bottleneck"]["power"] != 0
        or plan["labels"] != probe.NAMES
        or probe.NAMES[0] != "neutral"
        or prior.SPEC["random_seed"] != 116091
        or any(prior.CONFIG[k] != plan["classifier"][k] for k in ("l2", "temperatures"))
        or MODELS["wide"] != BASE.views.PLAN["views"]["wide"]
        or VIEWS != set(FROZEN.pool.WIDTHS) | {"final"}
    ):
        raise ValueError("Incorrect classifier or encoder setup")
    return plan


def bases():
    large = committed(FROZEN.pool.FIT)["metadata"]
    earlier = committed(BASE.pool.FIT)["metadata"]
    if (
        large != FROZEN.fit.signature() | {"projection": large["projection"]}
        or earlier != BASE.views.signature() | {"projection": earlier["projection"]}
        or set(large["projection"]) != set(FROZEN.pool.WIDTHS)
    ):
        raise ValueError("Changed source training lineage")
    maps = {
        k: BASE.stream.basis(FROZEN.pool.ROOT / "pca" / f"{k}.npz", sha)
        for k, sha in large["projection"].items()
    }
    maps["final"] = BASE.stream.basis(
        BASE.pool.ROOT / "basis" / "final.npz", earlier["projection"]["final"]
    )
    if set(maps) != VIEWS or any(len(p.variance) != RANK for p in maps.values()):
        raise ValueError("Expected the registered projection rank")
    return maps


def project(stage):
    maps = bases()
    material = pool.read(stage)
    result = {}
    for split, arrays in material.items():
        result[split] = {k: FROZEN.fit.pca.reduce(maps[k], arrays[k], 0) for k in sorted(maps)}
    return result


def evidence(stage):
    paths = [data.PLAN, pool.HERE, HERE, data.receipt("features_" + stage)]
    if stage == "test":
        paths.append(data.receipt("fit"))
    elif stage != "development":
        raise ValueError("Unknown test phase")
    return {str(p): data.ps.committed(p) for p in paths}


def path(name):
    return data.ROOT / "fit" / f"{name}.npz"


def compare(before, after):
    if set(before) != set(after) or any(
        v.dtype != after[k].dtype or not np.array_equal(v, after[k]) for k, v in before.items()
    ):
        raise ValueError("Delivery classifier or predictions changed")


def restore(name, record):
    model = probe.read_arrays(path(name), record["sha256"])
    grid = record["grid"]
    schedule = [(p, t) for p in prior.CONFIG["l2"] for t in prior.CONFIG["temperatures"]]
    if (
        record["dimension"] != len(MODELS[name]) * RANK
        or [(r["l2"], r["temperature"]) for r in grid] != schedule
        or any(not math.isfinite(r["nll"]) or r["nll"] < 0 for r in grid)
        or record["selected"] != probe.best(grid)
        or any(v.dtype != np.float64 for v in model.values())
        or float(model["temperature"]) != grid[record["selected"]]["temperature"]
    ):
        raise ValueError("Changed calibration experiment")
    probe.probabilities(model, np.zeros((1, record["dimension"]), np.float32))
    return model


def fit_probes(verify):
    plan = design()
    target = data.receipt("fit")
    if not verify and (target.exists() or data.receipt("inputs_test").exists()):
        raise ValueError("Training is closed")
    expected = committed(target) if verify else None
    stamp = evidence("development")
    features = project("development")
    y, answers = [probe.targets(k, data.feats.panel(k)) for k in pool.STAGES["development"]]
    if any(
        2 * plan["split"][k] != len(v)
        for k, v in zip(pool.STAGES["development"], (y, answers), strict=True)
    ):
        raise ValueError("Changed development sample size")
    _, audit = prior.reassign(y)
    entries = {}
    for name in MODELS:
        model, selection = estimate(name, features["train"], y, features["validation"], answers)
        sha = (
            expected["models"][name]["sha256"] if verify else data.feats.publish(path(name), model)
        )
        record = selection | {"sha256": sha}
        saved = restore(name, record)
        compare(model, saved)
        x = stack(features["validation"], name)
        q = probe.probabilities(saved, x)
        result = probe.report(answers, q)
        chosen = selection["grid"][selection["selected"]]["nll"]
        if not math.isclose(result["nll"], chosen, rel_tol=0, abs_tol=1e-9):
            raise ValueError("Changed validation loss after reload")
        entries[name] = record | {"validation": result}
        print(
            name,
            selection["dimension"],
            round(result["accuracy"], 5),
            round(result["nll"], 5),
            flush=True,
        )
    measured = {"provenance": stamp, "reassigned": audit, "models": entries}
    if stamp != evidence("development"):
        raise ValueError("Changed development files")
    if verify:
        if measured != expected:
            raise ValueError("Unable to reproduce saved delivery calibration")
    else:
        write_once(target, measured)


def posterior():
    plan = design()
    locked = committed(data.receipt("predictions"))
    if locked["provenance"] != evidence("test"):
        raise ValueError("Changed prediction provenance")
    values = probe.read_arrays(PRED, locked["sha256"])
    if set(values) != set(MODELS) | {"exchanged", "uniform"}:
        raise ValueError("Unknown delivery conditions")
    n = 2 * plan["split"]["test"]
    if locked["rows"] != n:
        raise ValueError("Unknown held sample size")
    compare(values, controls({k: values[k] for k in MODELS}, n))
    return values


def predict(verify):
    plan = design()
    stamp = evidence("test")
    target = data.receipt("predictions")
    if not verify and (target.exists() or data.receipt("test").exists()):
        raise ValueError("Predictions already sealed")
    trained = committed(data.receipt("fit"))
    if set(trained["models"]) != set(MODELS) or trained["provenance"] != evidence("development"):
        raise ValueError("Incomplete or stale development models")
    x = project("test")["test"]
    n = 2 * plan["split"]["test"]
    values = controls(
        {k: probe.probabilities(restore(k, r), stack(x, k)) for k, r in trained["models"].items()},
        n,
    )
    if stamp != evidence("test"):
        raise ValueError("Changed test lineage")
    if verify:
        compare(values, posterior())
    else:
        sha = data.feats.publish(PRED, values)
        compare(values, probe.read_arrays(PRED, sha))
        write_once(target, {"sha256": sha, "provenance": stamp, "rows": n})
    print("replay" if verify else "sealed", len(values), n, probe.K, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("fit", "predict"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    (fit_probes if args.mode == "fit" else predict)(args.verify)
