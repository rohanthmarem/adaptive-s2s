import argparse
import time
from pathlib import Path

import numpy as np

from scripts import v6_humdial_data as d
from scripts import v6_prosem as ps
from scripts.v6_cache import cached, digest, save

SPEC = d.PLAN["evaluation"]
MODELS = tuple(SPEC["models"])
GROWTH = tuple(SPEC["growth"])
SEEDS = tuple(SPEC["seeds"])
DIRECTORY = d.ROOT / "predictions"
PANEL = d.ROOT / "logits.npz"


def variants(name):
    if name in MODELS:
        return [name]
    if name not in GROWTH:
        raise ValueError("Unknown acoustic readout")
    return [f"{name}.{seed}" for seed in SEEDS]


def names():
    return [arm for model in (*MODELS, *GROWTH) for arm in variants(model)]


def verify(preds, expected):
    if set(expected) != set(preds) or len(preds) != len(expected):
        raise ValueError("Missing models or unexpected data in prediction archive")
    for key, x in preds.items():
        if x.shape != (2, d.N, 7) or x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError(f"Invalid score block {key}")


def collapse(result):
    from scripts.v6_italian_predict import seven

    if set(result) != {"actor", "listener"}:
        raise ValueError("Invalid growth readout")
    return np.stack([seven(result[k]) for k in ("actor", "listener")])


def stamp():
    from scripts import v6_italian_predict as base
    from scripts import v6_listener_predict as grow

    d.check()
    root, _, runs = grow.manifest()
    common = {
        "inputs": ps.committed(d.LOCK),
        "code": {
            name: ps.committed(Path("scripts") / name)
            for name in [
                "v6_humdial_predict.py",
                "v6_italian_predict.py",
                "v6_listener_predict.py",
                "v6_evaluate.py",
            ]
        },
        "grown_models": ps.committed(grow.train.DEV),
    }
    result = {}
    if set(runs) != set(names()) - set(MODELS):
        raise ValueError("Growth seed mismatch")
    for arm in names():
        if arm in MODELS:
            sha = digest(base.checkpoint(arm))
        else:
            sha = runs[arm]["weights"]
        result[arm] = common | {"model": arm, "weights": sha}
    return root, runs, result


def predict_one(name, root, runs, raw):
    from scripts import v6_italian_predict as base
    from scripts import v6_listener_predict as grow

    if name in MODELS:
        model, calibration = base.load(base.checkpoint(name), name)
        values = base.predict(model, calibration, raw, False)
        if not np.array_equal(raw["ticks"], values["ticks"]):
            raise ValueError("Changed lengths")
        return np.stack([values["actor"], values["listener"]])
    state = grow.snapshot(root, name, runs)
    model = grow.train.fit.network(state).eval()
    calibration = state["calibration"]
    del state
    return collapse(grow.forecast(model, calibration, raw))


def predict(seconds):
    import torch

    started = time.monotonic()
    torch.set_num_threads(1)
    root, runs, stamps = stamp()
    with np.load(d.FRAMES, allow_pickle=False) as data:
        raw = dict(data)
    if set(raw) != {"frames", "ticks"} or len(raw["ticks"]) != d.N:
        raise ValueError("Predictions require unlabelled features")
    for arm, meta in stamps.items():
        path = DIRECTORY / (arm + ".npz")
        if cached(path, meta):
            continue
        if time.monotonic() - started >= seconds:
            return
        with torch.inference_mode():
            logits = predict_one(arm, root, runs, raw)
        verify({arm: logits}, [arm])
        save(path, meta, {"logits": logits})
        print(arm, len(raw["ticks"]), round(time.monotonic() - started, 2), flush=True)


def freeze():
    from scripts.v6_prosem_audio import publish

    _, _, stamps = stamp()
    data = {}
    for arm, meta in stamps.items():
        path = DIRECTORY / (arm + ".npz")
        if not cached(path, meta):
            raise ValueError(f"Missing or stale inference for {arm}")
        with np.load(path, allow_pickle=False) as raw:
            if set(raw) != {"logits"}:
                raise ValueError("Unexpected metadata in predictions")
            data[arm] = raw["logits"]
    verify(data, names())
    checksum = publish(PANEL, data)
    ps.write_json(
        d.PREDICTIONS,
        {
            "inputs": ps.committed(d.LOCK),
            "plan": ps.committed(d.CONFIG),
            "files": stamps,
            "logits": checksum,
            "shape": [len(data), 2, d.N, 7],
        },
    )
    print(len(data), d.N, checksum)


def sealed():
    from scripts.v6_prosem_audio import load

    expected = ps.checked(d.PREDICTIONS, ps.committed(d.PREDICTIONS))
    if (
        expected["plan"] != ps.committed(d.CONFIG)
        or expected["inputs"] != ps.committed(d.LOCK)
        or set(expected["files"]) != set(names())
        or expected["shape"] != [len(names()), 2, d.N, 7]
    ):
        raise ValueError("Unexpected panel")
    d.check()
    preds = load(PANEL, expected["logits"])
    verify(preds, names())
    return preds


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("predict", "freeze"))
    parser.add_argument("--seconds", default=480.0, type=float)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        predict(args.seconds)
