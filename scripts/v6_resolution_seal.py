import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.resolution import FrameResolution
from scripts import run_v6_resolution as job
from scripts import v6_resolution_gpu as worker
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
        or worker.state_digest(payload["weights"]) != record["state"]
    ):
        raise ValueError("Training arm is inconsistent")
    model = worker.initialization(plan, "cpu")
    original = model.state_dict()
    values = payload["weights"]
    if set(original) != set(values) or any(
        t.shape != values[k].shape or t.dtype != values[k].dtype or not values[k].isfinite().all()
        for k, t in original.items()
    ):
        raise ValueError("Invalid projected weights")
    if not any(
        k.startswith("branch.") and not torch.equal(values[k], v) for k, v in original.items()
    ):
        raise ValueError("Branch did not change")
    model.load_state_dict(values, strict=True)
    return model


def check_training(plan, proof):
    p = plan["optimizer"]
    n = plan["source"]["windows"]
    count = math.ceil(n / p["batch"])
    steps = p["epochs"] * count
    subset = np.random.default_rng(p["norm_seed"]).permutation(n)[: p["subset"]]
    reference = worker.initialization(plan, "cpu")
    params = sum(t.numel() for t in reference.parameters())
    branch = sum(t.numel() for t in reference.branch.parameters())
    backoffs = proof["backoffs"]
    if (
        proof["trainable"] != params
        or proof["branch"] != branch
        or proof["windows"] != n * p["epochs"]
        or proof["updates"] != steps
        or proof["permutation"] != worker.order_digest(subset)
        or not re.fullmatch("[a-f0-9]{64}", proof["initial"])
        or len(proof["epochs"]) != p["epochs"]
        or sorted(backoffs) != backoffs
        or any(type(j) is not int or not 1 <= j <= steps or backoffs.count(j) > 4 for j in backoffs)
        or len(backoffs) > 8
    ):
        raise ValueError("Paired training evidence does not match the registered workload")
    for i, (order, info) in enumerate(zip(worker.epochs(n, p), proof["epochs"], strict=True), 1):
        if (
            info["epoch"] != i
            or info["order"] != worker.order_digest(order)
            or set(info["loss"]) != set(plan["conditions"])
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
                or abs(sum(row[1:4]) + 0.5 * row[4] - row[0]) > 2e-5
            ):
                raise ValueError("Invalid training loss")
    return {
        "branch": branch,
        "layers": len(reference.branch.layers),
        "updates": steps,
        "local_initial_match": worker.state_digest(reference.state_dict()) == proof["initial"],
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
        or set(outputs) != set(plan["conditions"])
        or len({o["state"] for o in outputs.values()}) != len(plan["conditions"])
    ):
        raise ValueError("Incomplete or unpaired resolution experiment")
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
    record = verify(root, plan, job.manifest(run, hashes), json.loads(path.read_bytes()))
    return {
        **record,
        "job": run,
        "receipt": digest(path),
        "verifier": digest(Path(__file__)),
        "parameters_with_parent": record["branch"] + plan["baseline"]["parameters"],
    }


def sealed():
    lock = committed(job.LOCK)
    if lock != verified(lock["job"]):
        raise ValueError("Trained models or protocol changed")
    return lock


def load_encoder(mode):
    plan = job.design()
    record = sealed()
    key = "ordered" if mode == "reversed" else mode
    if key not in job.ARMS:
        raise ValueError("Unknown resolution branch")
    path = job.ROOT / record["job"] / (key + ".pt")
    child = read_student(path, key, plan, digest(job.PLAN), record["outputs"][key])
    parent = worker.prepared_base(Path(plan["baseline"]["path"]), plan)
    return FrameResolution(parent, child.branch).eval().requires_grad_(False)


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
