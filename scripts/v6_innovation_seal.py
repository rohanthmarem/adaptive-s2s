import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.innovation import DualScale
from scripts import run_v6_innovation as job
from scripts import v6_innovation_gpu as worker
from scripts import v6_language_features as language
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed


def read_student(path, mode, plan, plan_digest, record):
    if digest(path) != record["file"]:
        raise ValueError("Trained checkpoint was modified")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        set(payload) != {"arm", "plan", "weights"}
        or payload["arm"] != mode
        or payload["plan"] != plan_digest
        or worker.core.state_digest(payload["weights"]) != record["state"]
    ):
        raise ValueError("Training arm is inconsistent")
    model = worker.initial(plan)
    original = model.state_dict()
    values = payload["weights"]
    if set(original) != set(values) or any(
        t.shape != values[k].shape or t.dtype != values[k].dtype or not values[k].isfinite().all()
        for k, t in original.items()
    ):
        raise ValueError("Invalid projected weights")
    if not any(
        k.startswith("change.") and not torch.equal(values[k], v) for k, v in original.items()
    ):
        raise ValueError("Branch did not change")
    model.load_state_dict(values, strict=True)
    return model.eval().requires_grad_(False)


def check_training(plan, proof):
    p = plan["optimizer"]
    n = plan["source"]["windows"]
    count = math.ceil(n / p["batch"])
    steps = p["epochs"] * count
    subset = np.random.default_rng(p["norm_seed"]).permutation(n)[: p["subset"]]
    reference = worker.initial(plan)
    params = sum(t.numel() for t in reference.parameters())
    branch = sum(t.numel() for t in reference.change.parameters())
    backoffs = proof["backoffs"]
    if (
        proof["trainable"] != params
        or proof["branch"] != branch
        or proof["windows"] != n * p["epochs"]
        or proof["updates"] != steps
        or proof["permutation"] != worker.core.order_digest(subset)
        or not re.fullmatch("[a-f0-9]{64}", proof["initial"])
        or len(proof["epochs"]) != p["epochs"]
        or sorted(backoffs) != backoffs
        or any(type(j) is not int or not 1 <= j <= steps or backoffs.count(j) > 4 for j in backoffs)
        or len(backoffs) > 8
    ):
        raise ValueError("Paired training evidence does not match the registered workload")
    for i, (order, info) in enumerate(
        zip(worker.core.epochs(n, p), proof["epochs"], strict=True), 1
    ):
        if (
            info["epoch"] != i
            or info["order"] != worker.core.order_digest(order)
            or set(info["loss"]) != set(plan["arms"])
            or info["scale"] != 256 / (2 ** sum(j <= count * i for j in backoffs))
        ):
            raise ValueError("Optimizer trajectory does not match the registered schedule")
        for values in info["loss"].values():
            row = np.asarray(values, dtype=float)
            if (
                row.shape != (5,)
                or not np.isfinite(row).all()
                or min(row[1:]) < -1e-5
                or max(row[1:]) > 2.00001
                or abs(
                    sum(
                        row[j] * plan["loss"][name]
                        for j, name in enumerate(("speech", "mid", "final", "change"), 1)
                    )
                    - row[0]
                )
                > 2e-5
            ):
                raise ValueError("Invalid training loss")
    return {
        "branch": branch,
        "layers": len(reference.change.layers),
        "updates": steps,
        "local_initial_match": worker.core.state_digest(reference.state_dict()) == proof["initial"],
    }


def verify(root, plan, req, receipt):
    outputs = receipt["outputs"]
    if (
        receipt["job"] != req["job"]
        or json.loads((root / "request.json").read_bytes()) != req
        or digest(root / "request.json") != receipt["request"]
        or "T4" not in receipt["gpu"]
        or not 0 < receipt["seconds"] <= plan["optimizer"]["clock_cap_s"]
        or not 0 < receipt["peak"] < 16 * 2**30
        or set(outputs) != set(plan["arms"])
        or len({o["state"] for o in outputs.values()}) != len(plan["arms"])
    ):
        raise ValueError("Incomplete or unpaired change experiment")
    proof = receipt["proof"]
    info = check_training(plan, proof)
    for mode, record in outputs.items():
        if record["state"] == proof["initial"]:
            raise ValueError("Checkpoint matches initialization")
        read_student(root / (mode + ".pt"), mode, plan, req["files"][job.PLAN.name], record)
    return {
        **info,
        "outputs": outputs,
        "proof": proof,
        "seconds": receipt["seconds"],
        "gpu": receipt["gpu"],
        "torch": receipt["torch"],
        "peak": receipt["peak"],
        "request": receipt["request"],
    }


def verified(run):
    if not re.fullmatch("[a-f0-9]{32}", run):
        raise ValueError("Unknown training run")
    plan = job.design()
    _, hashes = job.sources()
    root = job.ROOT / run
    path = root / "receipt.json"
    record = verify(root, plan, job.manifest(run, hashes, plan), json.loads(path.read_bytes()))
    anchor = anchor_model(plan)
    sizes = committed(job.INPUTS)["parents"]
    anchor_count = sum(t.numel() for t in anchor.parameters())
    return {
        **record,
        "job": run,
        "receipt": digest(path),
        "verifier": digest(Path(__file__)),
        "parameters_with_parent": {
            name: anchor_count + sizes[name]["parameters"] + record["branch"] for name in sizes
        },
        "anchor_sha": language.data.SPEC["models"]["guided_medium232"],
    }


def sealed():
    lock = committed(job.LOCK)
    if lock != verified(lock["job"]):
        raise ValueError("Trained models or protocol changed")
    return lock


def anchor_model(plan):
    name = plan["initialization"]["anchor"]
    path = job.parent_path(name)
    if digest(path) != language.data.SPEC["models"][name]:
        raise ValueError("Changed streaming anchor")
    cfg = worker.EncoderConfig(
        **torch.load(path, weights_only=True, map_location="cpu", mmap=True)["config"]
    )
    return job.original(
        path,
        language.data.SPEC["models"][name],
        plan["design"]["width"],
        cfg.layers,
        plan["design"]["channels"],
    )


def load_encoder(mode):
    if mode not in job.ARMS:
        raise ValueError("Unknown change path")
    plan = job.design()
    record = sealed()
    branch = read_student(
        job.ROOT / record["job"] / (mode + ".pt"),
        mode,
        plan,
        digest(job.PLAN),
        record["outputs"][mode],
    )
    name, kind = mode.split("_")
    source = committed(job.INPUTS)["parents"][name]
    parent = worker.read_parent(job.ROOT / (name + ".pt"), source)
    model = (
        DualScale(anchor_model(plan), parent, branch.change, kind == "delta")
        .eval()
        .requires_grad_(False)
    )
    if sum(t.numel() for t in model.parameters()) != record["parameters_with_parent"][name]:
        raise ValueError("Invalid assembled parameter count")
    return model


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--freeze")
    task.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        result = verified(args.freeze)
        write_once(job.LOCK, result)
    else:
        result = sealed()
    print(
        result["job"],
        result["updates"],
        result["parameters_with_parent"],
        result["local_initial_match"],
        digest(job.LOCK),
    )
