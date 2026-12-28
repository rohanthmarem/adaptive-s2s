import argparse
import json
import math
import re
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from scripts import run_v6_listener as growth
from scripts import v6_listener_predict as prior
from scripts import v6_paired_depth_data as meta
from scripts import v6_paired_depth_gpu as gpu
from scripts import v6_study_job as remote
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

ROOT = growth.ROOT.with_name("paired_depth")
PLAN = growth.EXP / "paired_depth_plan.json"
SPEC = json.loads(PLAN.read_bytes())
PROGRAM = "v6_paired_depth_gpu.py"


def lock(depth):
    if depth not in SPEC["arms"]:
        raise ValueError("Unregistered depth")
    return PLAN.with_name(f"paired_depth_{depth}_dev.json")


def checked_plan():
    if committed(PLAN) != SPEC or any(digest(Path(k)) != v for k, v in SPEC["pins"].items()):
        raise ValueError("Changed training protocol")


def names(depth):
    return [f"{depth}.{variant}.{seed}" for variant, seed in gpu.trials(SPEC, depth)]


@torch.inference_mode()
def identity(initial, sample):
    parent, extended = (gpu.build(initial, mode, SPEC).eval() for mode in ("flat", "deep"))

    def run(net):
        return (net.encode(sample[0])[0], *net(*sample))

    errors = []
    for left, right in zip(run(parent), run(extended), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=SPEC["basis"]["max_error"])
        errors.append(float((left - right).abs().max()))
    return {
        depth: {"parameters": sum(p.numel() for p in m.parameters()), "config": asdict(m.cfg)}
        for depth, m in (("flat", parent), ("deep", extended))
    }, errors


def prepare(folder, job, depth):
    checked_plan()
    root, _, runs = prior.manifest()
    fields, counts = growth.examples()
    groups = meta.assignments(growth, fields)
    data = gpu.listener.Examples(fields, "mixed", "cpu")
    archive = folder / "examples.npz"
    np.savez(archive, **fields, group=groups)
    module = Path("src/adaptive_s2s")
    paths = [
        PLAN,
        Path(gpu.__file__),
        Path(gpu.listener.__file__),
        Path(gpu.base.__file__),
        module / "paired_depth.py",
        module / "streaming_affect.py",
        archive,
    ]
    errors = {}
    parents = {}
    for seed in SPEC["train"]["seeds"]:
        name = f"mixed.grown.{seed}"
        original = prior.snapshot(root, name, runs)
        sizes, err = identity(original, data.batch(data.dev[:6]))
        errors[str(seed)] = err
        parents[str(seed)] = sizes[depth]
        del original
    files = {p.name: p for p in paths} | {
        f"{s}.pt": root / f"mixed.grown.{s}.pt" for s in SPEC["train"]["seeds"]
    }
    code = [Path(p) for p in (__file__, meta.__file__, prior.__file__, growth.__file__)]
    return files, {
        "job": job,
        "depth": depth,
        "parents": parents,
        "counts": counts,
        "errors": errors,
        "groups": int(groups.max() + 1),
        "files": {k: digest(v) for k, v in files.items()},
        "code": {str(p): digest(p) for p in code},
    }


def launch(depth, preview):
    job = uuid.uuid4().hex
    if lock(depth).exists() and not preview:
        raise ValueError("This depth already has locked models")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        files, request = prepare(folder, job, depth)
        dest = folder / "preview" if preview else ROOT / job
        cmd = remote.assemble(folder, dest, "paired_depth", PROGRAM, files, request, timeout=15000)
        print(
            job,
            depth,
            cmd.count("--upload"),
            request["groups"],
            request["parents"]["32677"]["parameters"],
            request["errors"],
            flush=True,
        )
        if not preview:
            remote.execute(cmd)


def verify(root, name, depth, seed, data, groups, trial, record):
    params = SPEC["train"]
    scores = root / f"{name}.npy"
    path = root / f"{name}.pt"
    source = trial["parents"][str(seed)]
    if (
        record["weights"] != digest(path)
        or record["predictions"] != digest(scores)
        or record["parameters"] != source["parameters"]
        or record["schedule"] != gpu.audit(data, groups, SPEC, seed)
        or record["steps"] != math.ceil(len(data.train) / params["batch_size"]) * params["epochs"]
    ):
        raise ValueError("Model, training or schedule drift")
    raw = np.load(scores, allow_pickle=False)
    count = params["epochs"] + 1
    if raw.shape != (count, len(data.dev), 2, 8) or not np.isfinite(raw).all():
        raise ValueError("Incomplete validation grid")
    checked = [
        gpu.listener.calibrate(a, data.targets[data.dev, 1], data.codes[data.dev], SPEC["tuning"])
        for a in raw
    ]
    best = growth.verify_selection(record, checked, count)
    snap = torch.load(path, map_location="cpu", weights_only=True)
    if (
        snap["config"] != source["config"] | {"dropout": params["dropout"]}
        or snap["calibration"] != record["grid"][best]["calibration"]
    ):
        raise ValueError("Model shape or calibration mismatch")
    replay, _ = gpu.listener.evaluate(gpu.listener.network(snap), data, SPEC)
    np.testing.assert_allclose(replay, raw[best], rtol=0.0002, atol=0.002)
    print(name, best, round(checked[best]["loss"], 6), flush=True)
    return record | {"replay_max_abs": float(np.abs(replay - raw[best]).max())}, raw[0]


def freeze(depth, job):
    if not re.fullmatch("[a-f0-9]{32}", job):
        raise ValueError("Invalid job")
    root = ROOT / job
    request = root / "request.json"
    receipt = root / "receipt.json"
    trial = json.loads(request.read_bytes())
    result = json.loads(receipt.read_bytes())
    if (
        result["request"] != digest(request)
        or result["job"] != job
        or set(result["runs"]) != set(names(depth))
    ):
        raise ValueError("Incomplete training receipt")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        _, rebuilt = prepare(folder, job, depth)
        with np.load(folder / "examples.npz", allow_pickle=False) as z:
            bank = dict(z)
    if trial != rebuilt:
        raise ValueError("Input manifest mismatch")
    groups = bank.pop("group")
    data = gpu.listener.Examples(bank, "mixed", "cpu")
    checks, initial = {}, {}
    for (_, seed), name in zip(gpu.trials(SPEC, depth), names(depth), strict=True):
        checks[name], start = verify(
            root, name, depth, seed, data, groups, trial, result["runs"][name]
        )
        if seed not in initial:
            parents, _, runs = prior.manifest()
            parent = prior.snapshot(parents, f"mixed.grown.{seed}", runs)
            initial[seed], _ = gpu.listener.evaluate(gpu.listener.network(parent), data, SPEC)
            del parent
        np.testing.assert_allclose(start, initial[seed], atol=0.002, rtol=0.0002)
    write_once(lock(depth), result | {"inputs": trial, "receipt": digest(receipt), "runs": checks})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("depth", choices=SPEC["arms"])
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--preview", action="store_true")
    action.add_argument("--launch", action="store_true")
    action.add_argument("--freeze")
    args = cli.parse_args()
    if args.freeze:
        freeze(args.depth, args.freeze)
    else:
        launch(args.depth, args.preview)
