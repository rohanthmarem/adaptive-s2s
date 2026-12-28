import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import log_softmax, logsumexp

from scripts import v6_exits_report as out
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

run = out.run
PLAN = run.PLAN.with_name("merge_plan.json")
SPEC = json.loads(PLAN.read_bytes())
ROOT = run.ROOT.with_name("exits_merge")
DEV = PLAN.with_name("merge_dev.json")
PREDICTIONS = PLAN.with_name("merge_predictions.json")


def inputs():
    run.checked_plan()
    if (
        committed(PLAN) != SPEC
        or set(SPEC["parents"]) != set(run.SPEC["studies"])
        or SPEC["seeds"] != run.SPEC["seed_order"]
        or SPEC["modes"] != run.SPEC["regimes"]
        or tuple(SPEC["depths"]) != run.DEPTHS
    ):
        raise ValueError("Incompatible merge design")
    for name, sha in SPEC["pins"].items():
        if digest(Path(name)) != sha:
            raise ValueError(f"Changed merge input {name}")
    paths = [
        PLAN,
        Path("scripts/v6_exits_merge.py"),
        Path("scripts/v6_exits_merge_score.py"),
        *(run.lock(p) for p in SPEC["parents"]),
    ]
    return {str(p): digest(p) for p in paths}


def members(parent, variant):
    if parent not in SPEC["parents"] or variant not in SPEC["variants"]:
        raise ValueError("Unregistered merge")
    return [
        f"{parent}.{mode}.{seed}" for seed in SPEC["seeds"] for mode in SPEC["variants"][variant]
    ]


def groups():
    for parent in SPEC["parents"]:
        for variant in SPEC["variants"]:
            yield parent, variant, f"{parent}.{variant}"


@torch.no_grad()
def average_parameters(states, count):
    if count < 2:
        raise ValueError("Expected multiple models")
    result = {}
    constants = set(SPEC["constants"])
    seen = 0
    for seen, state in enumerate(states, 1):
        if seen > count or set(state) != {"config", "weights"}:
            raise ValueError("Expected uncalibrated siblings only")
        weights = state["weights"]
        if seen == 1:
            config = state["config"].copy()
            if not constants < set(weights):
                raise ValueError("Missing normalization or network weights")
        elif config != state["config"] or weights.keys() != result.keys():
            raise ValueError("Mixed architectures")
        for key, value in weights.items():
            if (
                value.device.type != "cpu"
                or value.dtype != torch.float32
                or not torch.isfinite(value).all()
            ):
                raise ValueError("Expected finite CPU float32 parameters")
            if seen == 1:
                result[key] = value.clone()
            elif result[key].shape != value.shape:
                raise ValueError("Incompatible parameter dimensions")
            elif key in constants:
                if not torch.equal(result[key], value):
                    raise ValueError("Changed normalization")
            else:
                result[key].lerp_(value, 1 / seen)
        del weights, state
    if seen != count or any(not torch.isfinite(value).all() for value in result.values()):
        raise ValueError("Incomplete or nonfinite merge")
    return {"weights": result, "config": config}


def merge(root, runs, names):
    if len(set(names)) != len(names) or not set(names) <= runs.keys():
        raise ValueError("Repeated or missing checkpoint")

    def states():
        for name in names:
            path = root / (name + ".pt")
            if digest(path) != runs[name]["weights"]:
                raise ValueError("Checkpoint differs from verified run")
            yield torch.load(path, map_location="cpu", weights_only=True)

    return average_parameters(states(), len(names))


def network_seal(state):
    h = hashlib.sha256(json.dumps(state["config"], sort_keys=True, allow_nan=False).encode())
    for name, tensor in sorted(state["weights"].items()):
        h.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)]).encode())
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def ensemble(values, n):
    if len(values) != len(SPEC["modes"]) * len(SPEC["seeds"]):
        raise ValueError("Wrong number of forecasts")
    for v in values:
        out.prior.validate(v, n)
    result = {}
    for head in SPEC["heads"]:
        block = np.stack([v[head] for v in values]).astype(np.float64)
        result[head] = logsumexp(log_softmax(block, axis=2), axis=0) - np.log(len(values))
    out.prior.validate(result, n)
    return result


def calibrated_model(root, runs, parent, variant, data):
    names = members(parent, variant)
    state = merge(root, runs, names)
    seal = network_seal(state)
    model = run.gpu.listener.network(state).eval()
    del state
    logits = run.gpu.development(out.ExitReader(model), data, run.TRAIN["batch_size"])
    calibration = run.gpu.calibrations(logits, data, run.growth.SPEC)
    return {
        "net": seal,
        "members": {name: runs[name]["weights"] for name in names},
        "parameters": sum(p.numel() for p in model.parameters()),
        "logits": hashlib.sha256(logits.tobytes()).hexdigest(),
        "depths": {str(k): s for k, s in zip(run.DEPTHS, calibration, strict=True)},
    }


def development():
    files = inputs()
    sources = {p: out.sources(p) for p in SPEC["parents"]}
    data = run.gpu.listener.Examples(run.growth.examples()[0], "mixed", "cpu")
    checks = {}
    start = time.monotonic()
    for parent, variant, key in groups():
        stats = calibrated_model(*sources[parent], parent, variant, data)
        checks[key] = stats
        print(
            key,
            [round(s["loss"], 6) for s in stats["depths"].values()],
            round(time.monotonic() - start, 2),
            flush=True,
        )
    write_once(DEV, {"sources": files, "models": checks, "rows": len(data.dev)})


def verified_dev():
    dev = committed(DEV)
    if dev["sources"] != inputs() or set(dev["models"]) != {key for _, _, key in groups()}:
        raise ValueError("Changed merge fit")
    return dev["models"]


def restore(parent, variant, record):
    root, runs = out.sources(parent)
    names = members(parent, variant)
    state = merge(root, runs, names)
    if record["members"] != {n: runs[n]["weights"] for n in names} or record["net"] != network_seal(
        state
    ):
        raise ValueError("Merged weights differ from development")
    return run.gpu.listener.network(state).eval(), {
        d: record["depths"][str(d)]["calibration"] for d in run.DEPTHS
    }


def families():
    for parent in SPEC["parents"]:
        for variant in [*SPEC["variants"], "ensemble"]:
            yield parent, variant, f"{parent}.{variant}"


def binding():
    path = out.inputs.LOCK
    models = verified_dev()
    panel = committed(path)
    jobs = {}
    receipt = {"data": digest(path), "dev": digest(DEV), "predictions": {}}
    for p in SPEC["parents"]:
        manifest = out.verified(p)
        jobs[p] = run.ROOT / manifest["job"]
        receipt["predictions"][p] = digest(out.prediction_lock(p))
    return models, panel, jobs, receipt


def files(key, domain, receipt):
    for depth in run.DEPTHS:
        name = f"{key}.{depth}"
        path = ROOT / "held" / name / (domain + ".npz")
        yield depth, name, path, {"inputs": receipt, "name": name, "domain": domain}


def mixed_forecast(folder, parent, domain, depth):
    heads = []
    for member in members(parent, "both"):
        path = folder / "held" / out.expanded(member, depth) / (domain + ".npz")
        with np.load(path, allow_pickle=False) as z:
            heads.append(dict(z))
    return ensemble(heads, out.inputs.COUNTS[domain])


def predict(seconds):
    start = time.monotonic()
    if PREDICTIONS.exists():
        raise ValueError("Already sealed")
    models, panel, jobs, receipt = binding()
    for parent, variant, key in families():
        net = None
        for domain in out.inputs.COUNTS:
            pending = [
                (d, path, stamp)
                for d, _, path, stamp in files(key, domain, receipt)
                if not cached(path, stamp)
            ]
            if not pending:
                continue
            if time.monotonic() - start >= seconds:
                return
            if variant == "ensemble":
                values = {d: mixed_forecast(jobs[parent], parent, domain, d) for d, _, _ in pending}
            else:
                if net is None:
                    net, calibration = restore(parent, variant, models[key])
                values = out.forecast(net, calibration, out.inputs.load(domain, panel))
            for d, path, stamp in pending:
                save(path, stamp, values[d])
            print(key, domain, round(time.monotonic() - start, 2), flush=True)
        del net


def inventory():
    _, _, jobs, receipt = binding()
    forecasts = {}
    for parent, variant, key in families():
        for domain, n in out.inputs.COUNTS.items():
            for d, name, path, stamp in files(key, domain, receipt):
                if not cached(path, stamp):
                    raise ValueError(f"Missing or changed prediction {path}")
                with np.load(path, allow_pickle=False) as data:
                    out.prior.validate(dict(data), n)
                    if variant == "ensemble":
                        for head, expected in mixed_forecast(
                            jobs[parent], parent, domain, d
                        ).items():
                            np.testing.assert_array_equal(data[head], expected)
                forecasts.setdefault(name, {})[domain] = digest(path)
    return {"inputs": receipt, "models": forecasts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["dev", "predict", "freeze"])
    parser.add_argument("--seconds", type=float, default=86400)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "dev":
        development()
    elif args.stage == "predict":
        predict(args.seconds)
    else:
        write_once(PREDICTIONS, inventory())
