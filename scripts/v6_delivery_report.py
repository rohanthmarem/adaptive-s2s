import argparse
import math
import re

import numpy as np
import torch

from inkling_duplex.delivery_tokens import DeliveryTokens
from scripts import run_v6_delivery as runner
from scripts import v6_delivery_data as data
from scripts import v6_delivery_fit as gpu

ps = data.ps
STUDIES = data.PLAN["studies"]


def schedule(study, n, config):
    gpu.alias(study)
    orders, swaps = [], []
    for epoch in range(1, config["epochs"] + 1):
        seed = config["seed"]
        order = torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch))
        orders.append(gpu.fingerprint(order))
        exchanged = (
            torch.rand(n, generator=torch.Generator().manual_seed(303113 + seed + epoch)) < 0.5
        )
        swaps.append(int(exchanged.sum()) if study == "randomized" else 0)
    return orders, swaps


def audit(table, info, values, cfg, study, train_pairs, dev_pairs):
    epochs = cfg["epochs"]
    if (
        values.shape != (epochs, dev_pairs * 4)
        or values.dtype != np.float32
        or not np.isfinite(values).all()
        or (values > 0).any()
        or train_pairs <= 0
        or dev_pairs <= 0
    ):
        raise ValueError("Invalid delivery preference scores")
    orders, swaps = schedule(study, train_pairs, cfg)
    if (
        info["orders"] != orders
        or info["swaps"] != swaps
        or table.cfg.embedding != cfg["embedding_dimension"]
        or info["rms"] != table.rms
        or info["parameters"] != table.trainable
        or not re.fullmatch("[0-9a-f]{64}", info["initial"])
        or gpu.fingerprint(table.codes) == info["initial"]
        or not 0 <= info["replay_error"] <= cfg["restore_tolerance"]
    ):
        raise ValueError("Delivery table identity or schedule changed")
    scores = values.astype(np.float64)
    positive = scores[:, ::2]
    margins = positive - scores[:, 1::2]
    beta = cfg["beta"]
    costs = (np.logaddexp(0.0, -beta * margins) / beta - cfg["nll_weight"] * positive).mean(axis=1)
    selected = int(costs.argmin()) + 1
    if (
        len(info["training"]) != epochs
        or len(info["validation"]) != epochs
        or not all(math.isfinite(x) and x >= 0 for x in info["training"])
        or not np.allclose(costs, info["validation"], rtol=0, atol=1e-9)
        or info["epoch"] != selected
    ):
        raise ValueError("Delivery selection disagrees with the development trace")
    gap = margins[selected - 1].reshape(-1, 2)
    eps = data.PLAN["decoding"]["margin"]
    return {
        "selected": selected,
        "objective": costs.tolist(),
        "pairs": dev_pairs,
        "preferred": int((gap > eps).sum()),
        "tied": int((np.abs(gap) <= eps).sum()),
        "both": int((gap > eps).all(axis=1).sum()),
        "reversed": int((gap < -eps).all(axis=1).sum()),
    }


def paired(a, b):
    if (
        a["inputs"] != b["inputs"]
        or a["job"] == b["job"]
        or a["outputs"]["table.pt"] == b["outputs"]["table.pt"]
        or any(a["fit"][key] != b["fit"][key] for key in ("orders", "initial", "parameters", "rms"))
    ):
        raise ValueError("Incomparable supervised and randomized training")


def checked(study, job):
    record = runner.outputs(study, job)
    folder = runner.result(study, job)
    if (
        record["job"] != job
        or not 0 <= record["wiring"]["final"] < record["wiring"]["initial"]
        or not math.isfinite(record["wiring"]["initial"])
        or not record["peak_bytes"] > 0
        or not record["seconds"] > 0
    ):
        raise ValueError("Incomplete fitting or training check")
    for name, digest in record["outputs"].items():
        if ps.digest(folder / name) != digest:
            raise ValueError("Delivery artifact changed")
    table = DeliveryTokens.restore(
        torch.load(folder / "table.pt", map_location="cpu", weights_only=True)
    )
    scores = np.load(folder / "validation.npy", allow_pickle=False)
    manifest = data.read("language")
    train = manifest["inputs"]["train"]["pairs"]
    dev = manifest["inputs"]["validation"]["pairs"]
    cfg = data.FROZEN | data.TRAINING | {"stops": manifest["stops"]}
    result = audit(table, record["fit"], scores, cfg, study, train, dev)
    validation = gpu.loaded(data.ROOT / "language", "validation", manifest, cfg)
    repeated = (validation["target"][::2] == validation["target"][1::2]).all(dim=1).numpy()
    paired_scores = scores.reshape(len(scores), dev, 2, 2)
    if int(repeated.sum()) != manifest["inputs"]["validation"]["duplicates"] or not np.allclose(
        paired_scores[:, repeated, :, 0], paired_scores[:, repeated, :, 1], rtol=0, atol=1e-6
    ):
        raise ValueError("Identical reply control failed")
    return table, {
        "job": job,
        "record": record,
        "complete": ps.digest(folder / "complete.json"),
        "summary": result,
    }


def freeze(study, job):
    _, entry = checked(study, job)
    data.seal(study + "_dev", entry)
    print(study, entry["summary"])


def validated():
    models, records, hashes = {}, {}, {}
    for study in STUDIES:
        key = study + "_dev"
        expected = data.read(key)
        table, entry = checked(study, expected["job"])
        if expected != entry | {"design": ps.committed(data.DESIGN)}:
            raise ValueError("Delivery development record changed")
        hashes[study] = ps.committed(data.receipt(key))
        models[study] = table.requires_grad_(False)
        records[study] = entry["record"]
    paired(records["requested"], records["randomized"])
    return models, {"runs": hashes, "verification": data.pins(["scripts/v6_delivery_report.py"])}


def tables():
    models, stamp = validated()
    if data.read("tables") != stamp | {"design": ps.committed(data.DESIGN)}:
        raise ValueError("Delivery table release changed")
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", nargs=2, metavar=("STUDY", "JOB"))
    action.add_argument("--release", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze(*args.freeze)
    else:
        _, stamp = validated()
        data.seal("tables", stamp)
        print(stamp)
