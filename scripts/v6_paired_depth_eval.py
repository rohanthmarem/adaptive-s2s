import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from scripts import run_v6_paired_depth as train
from scripts import v6_listener_inputs as inputs
from scripts import v6_listener_predict as prior
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

LOCK = train.PLAN.with_name("paired_depth_predictions.json")


def sources():
    train.checked_plan()
    _, panel, _ = prior.manifest()
    paths = {}
    for depth in train.SPEC["arms"]:
        dev = committed(train.lock(depth))
        job = dev["job"]
        if not re.fullmatch("[a-f0-9]{32}", job) or set(dev["runs"]) != set(train.names(depth)):
            raise ValueError("Missing trained variants")
        root = train.ROOT / job
        spec = dev["inputs"]
        if (
            spec["job"] != job
            or spec["depth"] != depth
            or spec != json.loads((root / "request.json").read_bytes())
            or digest(root / "request.json") != dev["request"]
            or digest(root / "receipt.json") != dev["receipt"]
            or any(digest(Path(p)) != v for p, v in spec["code"].items())
        ):
            raise ValueError("Training drift")
        for file in (
            train.gpu.__file__,
            train.gpu.listener.__file__,
            train.gpu.base.__file__,
            train.PLAN,
            "src/adaptive_s2s/streaming_affect.py",
            "src/adaptive_s2s/paired_depth.py",
        ):
            if digest(Path(file)) != spec["files"][Path(file).name]:
                raise ValueError("Training dependencies changed")
        paths[depth] = (root, dev["runs"])
    return panel, paths


def cases(paths):
    files = [
        Path(__file__),
        Path(inputs.__file__),
        inputs.LOCK,
        Path(prior.__file__),
        Path("scripts/v6_evaluate.py"),
    ]
    deps = {str(p): digest(p) for p in files}
    for depth, (root, runs) in paths.items():
        lock = digest(train.lock(depth))
        for name in train.names(depth):
            if digest(root / (name + ".pt")) != runs[name]["weights"]:
                raise ValueError("Changed selected model")
            for domain, count in inputs.COUNTS.items():
                target = root / "held" / name / (domain + ".npz")
                yield (
                    root,
                    runs,
                    name,
                    domain,
                    count,
                    target,
                    {"inference": deps, "lock": lock, "model": name, "domain": domain},
                )


def predict(seconds):
    start = time.monotonic()
    panel, paths = sources()
    model = None
    current = None
    for root, runs, name, domain, n, target, stamp in cases(paths):
        if cached(target, stamp):
            continue
        if LOCK.exists():
            raise ValueError("Cannot alter locked predictions")
        if time.monotonic() - start >= seconds:
            return
        if name != current:
            del model
            state = prior.snapshot(root, name, runs)
            model = train.gpu.listener.network(state).eval()
            calibration = state["calibration"]
            del state
            current = name
        out = prior.forecast(model, calibration, inputs.load(domain, panel))
        prior.validate(out, n)
        save(target, stamp, out)
        print(name, domain, n, round(time.monotonic() - start, 2), flush=True)


def inventory():
    panel, paths = sources()
    for domain in panel:
        inputs.load(domain, panel)
    items = {}
    for _, _, name, domain, n, target, stamp in cases(paths):
        if not cached(target, stamp):
            raise ValueError("Incomplete prediction grid")
        with np.load(target, allow_pickle=False) as z:
            prior.validate(dict(z), n)
        items.setdefault(name, {})[domain] = digest(target)
    return {
        "development": {depth: digest(train.lock(depth)) for depth in paths},
        "jobs": {depth: root.name for depth, (root, _) in paths.items()},
        "models": items,
        "panel": digest(inputs.LOCK),
        "inference": digest(Path(__file__)),
    }


def verified():
    manifest = committed(LOCK)
    if manifest != inventory():
        raise ValueError("Changed prediction panel")
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["predict", "freeze"])
    cli.add_argument("--seconds", type=int, default=320)
    args = cli.parse_args()
    if args.stage == "predict":
        predict(args.seconds)
    else:
        record = inventory()
        write_once(LOCK, record)
        print(len(record["models"]), list(inputs.COUNTS.values()))
