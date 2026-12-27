import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from adaptive_s2s.affect_exits import DEPTHS, ExitReader
from scripts import run_v6_exits as run
from scripts import v6_listener_inputs as inputs
from scripts import v6_listener_predict as prior
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed


def prediction_lock(parent):
    return run.lock(parent).with_name(f"exits_{parent}_predictions.json")


def expanded(name, depth):
    arm, seed = name.rsplit(".", 1)
    return f"{arm}.{depth}.{seed}"


def sources(parent):
    run.checked_plan()
    dev = committed(run.lock(parent))
    job = dev["job"]
    if not re.fullmatch("[a-f0-9]{32}", job) or set(dev["runs"]) != set(run.names(parent)):
        raise ValueError("Incomplete development job")
    root = run.ROOT / job
    trial = dev["inputs"]
    if (
        trial["parent"] != parent
        or trial["job"] != job
        or digest(root / "receipt.json") != dev["receipt"]
        or digest(root / "request.json") != dev["request"]
        or trial != json.loads((root / "request.json").read_bytes())
    ):
        raise ValueError("Mismatched development receipt")
    for file, sha in trial["code"].items():
        if digest(Path(file)) != sha:
            raise ValueError("Training dependency drift")
    for file in (run.gpu.__file__, run.gpu.listener.__file__, run.gpu.base.__file__):
        if digest(Path(file)) != trial["files"][Path(file).name]:
            raise ValueError("Changed training code")
    return root, dev["runs"]


def load(root, name, record):
    path = root / (name + ".pt")
    if digest(path) != record["weights"]:
        raise ValueError("Model differs from selected checkpoint")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = run.gpu.listener.network(state).eval()
    settings = record["grid"][record["selected"]]["depths"]
    return model, {d: s["calibration"] for d, s in zip(DEPTHS, settings, strict=True)}


@torch.inference_mode()
def forecast(model, calibration, raw, batch_size=24):
    from v6_evaluate import calibrated

    if (
        model.training
        or set(raw) != {"ticks", "frames"}
        or batch_size < 1
        or set(calibration) != set(DEPTHS)
    ):
        raise ValueError("Expected a calibrated encoder and acoustic inputs")
    ticks = raw["ticks"]
    frames = raw["frames"]
    n = len(ticks)
    if (
        ticks.shape != (n,)
        or n == 0
        or ticks.dtype.kind not in "iu"
        or (ticks < 1).any()
        or frames.dtype != np.float32
        or frames.shape != (4 * int(ticks.sum()), 42)
        or not np.isfinite(frames).all()
    ):
        raise ValueError("Invalid feature counts or values")
    order = np.argsort(ticks, kind="stable")
    spans = torch.from_numpy(frames).split((ticks * 4).tolist())
    reader = ExitReader(model)
    result = {d: np.empty((n, 2, 8), dtype=np.float32) for d in DEPTHS}
    for offset in range(0, n, batch_size):
        ids = order[offset : offset + batch_size]
        x = pad_sequence([spans[i] for i in ids], batch_first=True)
        valid = torch.arange(x.size(1) // 4)[None, :] < torch.from_numpy(ticks[ids])[:, None]
        for depth, pair in reader(x, valid).items():
            result[depth][ids] = pair.numpy()
    forecasts = {}
    for depth, pair in result.items():
        actor = pair[:, 0]
        heard = calibrated(actor, pair[:, 1], calibration[depth])
        forecasts[depth] = {"actor": actor, "listener": heard}
        prior.validate(forecasts[depth], n)
    return forecasts


def cases(root, parent):
    dependencies = [
        run.lock(parent),
        inputs.LOCK,
        Path(__file__),
        Path(prior.__file__),
        Path(inputs.__file__),
        Path("scripts/v6_evaluate.py"),
    ]
    source = {str(p): digest(p) for p in dependencies}
    for name in run.names(parent):
        for domain in inputs.COUNTS:
            group = {}
            for depth in DEPTHS:
                key = expanded(name, depth)
                path = root / "held" / key / (domain + ".npz")
                group[depth] = (key, path, {"files": source, "model": key, "domain": domain})
            yield name, domain, group


def predict(parent, seconds):
    start = time.monotonic()
    root, runs = sources(parent)
    panel = committed(inputs.LOCK)
    current = None
    if prediction_lock(parent).exists():
        raise ValueError("Predictions already sealed")
    for name, domain, group in cases(root, parent):
        missing = [d for d, (_, path, stamp) in group.items() if not cached(path, stamp)]
        if not missing:
            continue
        if time.monotonic() - start >= seconds:
            return
        if current != name:
            model, calibration = load(root, name, runs[name])
            current = name
        x = inputs.load(domain, panel)
        outputs = forecast(model, calibration, x)
        for depth in missing:
            _, path, stamp = group[depth]
            save(path, stamp, outputs[depth])
        print(name, domain, len(x["ticks"]), round(time.monotonic() - start, 1), flush=True)


def inventory(parent):
    root, runs = sources(parent)
    panel = committed(inputs.LOCK)
    for domain in inputs.COUNTS:
        inputs.load(domain, panel)
    for name, record in runs.items():
        if digest(root / (name + ".pt")) != record["weights"]:
            raise ValueError("Changed checkpoint")
    items = {}
    for _, domain, group in cases(root, parent):
        for key, path, stamp in group.values():
            if not cached(path, stamp):
                raise ValueError(f"Incomplete results for {key} {domain}")
            with np.load(path, allow_pickle=False) as z:
                prior.validate(dict(z), inputs.COUNTS[domain])
            items.setdefault(key, {})[domain] = digest(path)
    return {
        "job": root.name,
        "dev": digest(run.lock(parent)),
        "models": items,
        "inputs": digest(inputs.LOCK),
        "inference": digest(Path(__file__)),
    }


def verified(parent):
    record = committed(prediction_lock(parent))
    if record != inventory(parent):
        raise ValueError("Changed sealed predictions")
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("parent", choices=run.SPEC["studies"])
    cli.add_argument("action", choices=["predict", "freeze"])
    cli.add_argument("--seconds", type=float, default=86400)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.action == "predict":
        predict(args.parent, args.seconds)
    else:
        write_once(prediction_lock(args.parent), inventory(args.parent))
