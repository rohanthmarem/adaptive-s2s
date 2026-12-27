import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from scripts import run_v6_listener as train
from scripts import v6_listener_inputs as inputs
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

BASE = train.SPEC["comparison"]["baseline"]
LOCK = train.DEV.with_name("listener_growth_predictions.json")


def names():
    return [BASE, *[train.key(row) for row in train.fit.trials(train.SPEC)]]


def validate(data, n):
    if (
        set(data) != {"actor", "listener"}
        or n < 1
        or any(
            x.shape != (n, 8) or x.dtype.kind != "f" or not np.isfinite(x).all()
            for x in data.values()
        )
    ):
        raise ValueError("Invalid listener predictions")


@torch.inference_mode()
def forecast(model, calibration, raw, batch_size=24):
    from v6_evaluate import calibrated

    if model.training or batch_size < 1 or set(raw) != {"ticks", "frames"}:
        raise ValueError("Expected a frozen encoder and acoustic inputs")
    ticks = raw["ticks"]
    n = len(ticks)
    if (
        ticks.shape != (n,)
        or n < 1
        or ticks.dtype.kind not in "iu"
        or np.any(ticks < 1)
        or raw["frames"].shape != (int(ticks.sum()) * 4, 42)
    ):
        raise ValueError("Invalid frame counts")
    order = np.argsort(ticks, kind="stable")
    segments = torch.from_numpy(raw["frames"]).split((ticks * 4).tolist())
    actor = np.empty((n, 8), np.float32)
    heard = np.empty_like(actor)
    for offset in range(0, n, batch_size):
        ids = order[offset : offset + batch_size]
        x = pad_sequence([segments[i] for i in ids], batch_first=True)
        valid = torch.arange(x.shape[1] // 4)[None, :] < torch.from_numpy(ticks[ids])[:, None]
        a, b, _ = model(x, valid)
        actor[ids], heard[ids] = a.numpy(), b.numpy()
    result = {"actor": actor, "listener": calibrated(actor, heard, calibration)}
    validate(result, n)
    return result


def manifest():
    if committed(train.PLAN) != train.SPEC:
        raise ValueError("Training plan changed")
    panel = committed(inputs.LOCK)
    dev = committed(train.DEV)
    job = dev["job"]
    if (
        len(job) != 32
        or any(c not in "0123456789abcdef" for c in job)
        or set(dev["runs"]) != set(names()[1:])
        or set(panel) != set(inputs.COUNTS)
    ):
        raise ValueError("Incomplete listener trial or data")
    root = train.ROOT / job
    request = dev["inputs"]
    if (
        digest(root / "receipt.json") != dev["receipt"]
        or digest(root / "request.json") != dev["request"]
        or request != json.loads((root / "request.json").read_bytes())
        or any(digest(Path(p)) != sha for p, sha in request["code"].items())
        or digest(train.PLAN) != request["files"][train.PLAN.name]
        or any(
            digest(Path(p)) != request["files"][Path(p).name]
            for p in (
                train.fit.__file__,
                train.fit.base.__file__,
                "src/adaptive_s2s/streaming_affect.py",
            )
        )
    ):
        raise ValueError("Changed training inputs")
    return root, panel, dev["runs"]


def snapshot(root, name, runs):
    if name == BASE:
        return train.initial()
    path = root / (name + ".pt")
    record = runs[name]
    if digest(path) != record["weights"]:
        raise ValueError("Changed listener model")
    snap = torch.load(path, map_location="cpu", weights_only=True)
    if snap["calibration"] != record["grid"][record["selected"]]["calibration"]:
        raise ValueError("Unselected listener calibration")
    return snap


def cases(root):
    dependencies = [
        train.DEV,
        inputs.LOCK,
        Path(__file__),
        Path(inputs.__file__),
        Path("scripts/v6_evaluate.py"),
    ]
    source = {str(p): digest(p) for p in dependencies}
    for name in names():
        for domain, count in inputs.COUNTS.items():
            path = root / "held" / name / (domain + ".npz")
            yield name, domain, count, path, {"files": source, "model": name, "domain": domain}


def predict(which, seconds):
    start = time.monotonic()
    root, panel, runs = manifest()
    model = None
    current = None
    for name, domain, count, path, stamp in cases(root):
        if which not in ("all", name) or cached(path, stamp):
            continue
        if LOCK.exists():
            raise ValueError("Refusing to change sealed predictions")
        if time.monotonic() - start >= seconds:
            return
        if current != name:
            del model
            state = snapshot(root, name, runs)
            model = train.fit.network(state).eval()
            calibration = state["calibration"]
            del state
            current = name
        raw = inputs.load(domain, panel)
        result = forecast(model, calibration, raw)
        validate(result, count)
        save(path, stamp, result)
        del raw
        print(name, domain, count, round(time.monotonic() - start, 2), flush=True)


def inventory():
    root, panel, runs = manifest()
    for domain in panel:
        inputs.load(domain, panel)
    items = {}
    for name, domain, n, path, stamp in cases(root):
        if not cached(path, stamp):
            raise ValueError(f"Incomplete forecasts {name} {domain}")
        if name != BASE and digest(root / (name + ".pt")) != runs[name]["weights"]:
            raise ValueError("Changed trial checkpoint")
        with np.load(path, allow_pickle=False) as z:
            validate(dict(z), n)
        items.setdefault(name, {})[domain] = digest(path)
    return {
        "job": root.name,
        "dev": digest(train.DEV),
        "panel": digest(inputs.LOCK),
        "inference": digest(Path(__file__)),
        "models": items,
    }


def verified():
    record = committed(LOCK)
    if record != inventory():
        raise ValueError("Sealed forecasts differ from saved outputs")
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["freeze", "all", *names()])
    p.add_argument("--seconds", type=float, default=86400)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.action == "freeze":
        write_once(LOCK, inventory())
    else:
        predict(args.action, args.seconds)
