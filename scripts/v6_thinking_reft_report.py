import argparse
import math

import numpy as np
import torch

from scripts import run_v6_thinking_reft as job
from scripts import v6_reply_batch_audit as batch
from scripts import v6_thinking_reft_score as outcomes
from scripts.v6_nv_hold import write_once

worker = job.worker
data = job.data
ps = job.ps
hashes = worker.native.audit
REFERENCE = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"


def validate_state(path, arm, cfg, record):
    state = torch.load(path, weights_only=True, map_location="cpu")
    shapes = cfg["shapes"] | {"anchor": [cfg["embedding_dimension"]]}
    if set(state) != set(shapes) or any(
        not isinstance(tensor, torch.Tensor)
        or tensor.dtype != torch.float32
        or list(tensor.shape) != shapes[k]
        or not torch.isfinite(tensor).all()
        for k, tensor in state.items()
    ):
        raise ValueError("Incomplete or nonfinite intervention")
    anchor = state["anchor"]
    edit = worker.PromptEdit(arm, cfg["layer"], cfg["pad"], anchor, cfg["rank"], cfg["seed"])
    if (
        hashes.hash_tensors([("train_mean", anchor)]) != record["anchor"]
        or hashes.model_hash(edit) != record["wiring"]["before"]
        or {k: p.numel() for k, p in edit.named_parameters()} != record["trainable"]
    ):
        raise ValueError("Changed train-only mean or intervention initialization")
    edit.load_state_dict(state, strict=True)
    final = hashes.model_hash(edit)
    if final != record["arms"][arm]["trained"] or final == record["wiring"]["before"]:
        raise ValueError("Missing intervention update")


def training(root, record, cfg, train):
    n = len(train["pairs"])
    steps = cfg["epochs"]
    lengths = worker._lengths(train["audio"], cfg["pad"]) - 1
    trace = {
        "greedy": 0,
        "teacher": 4 * n * steps,
        "teacher_positions": 2 * int(lengths[train["pairs"]].sum()) * steps,
        "greedy_positions": 0,
        "cached": 0,
        "bypass": 0,
    }
    for arm in worker.ARMS:
        result = record["arms"][arm]
        coins = [
            int(worker.native.base.exchange(n, e, cfg["seed"]).sum()) if arm == "exchange" else 0
            for e in range(1, steps + 1)
        ]
        losses = result["training"]
        if (
            result["positions"] != trace
            or result["swaps"] != coins
            or len(losses) != steps
            or not np.isfinite(losses).all()
            or min(losses) < 0
        ):
            raise ValueError("Intervention training trace does not match the language order")
        validate_state(root / f"{arm}.pt", arm, cfg, record)


def positions(panels, lengths, cfg, zero):
    totals = dict.fromkeys(
        ("greedy", "teacher", "greedy_positions", "teacher_positions", "cached", "bypass"), 0
    )
    for panel, sizes in zip(panels, lengths, strict=True):
        rows, targets = panel["candidates"].shape[:2]
        last = int((worker._lengths(panel["audio"], cfg["pad"]) - 1).sum())
        totals["greedy"] += rows
        totals["teacher"] += rows * targets
        totals["greedy_positions"] += last
        totals["teacher_positions"] += last * targets
        totals["cached"] += rows * (int(sizes.max()) - 1)
    if zero:
        totals["bypass"] = totals["greedy"] + totals["teacher"]
    return totals


def verify(root, record, receipt):
    stamp = job.manifest(receipt)
    cfg = worker.settings(job.CFG, stamp)
    expected = {f"{k}.pt" for k in worker.ARMS} | {f"{k}.npz" for k in worker.OUTPUTS}
    check = record["wiring"]
    effects = record["interaction_rms"]
    parity = record["zero"]
    if (
        set(record["outputs"]) != expected
        or any(
            (root / k).is_symlink() or ps.digest(root / k) != v
            for k, v in record["outputs"].items()
        )
        or record["frozen"] != REFERENCE
        or set(record["arms"]) != set(worker.ARMS)
        or set(record["positions"]) != set(worker.OUTPUTS)
        or record["crosses"] != len(worker.AFFECTS) * job.CFG["cohort"]["val"]["scripts"]
        or set(effects) != set(worker.OUTPUTS)
        or effects["zero"] is not None
        or any(not 0 <= effects[k] < math.inf for k in worker.OUTPUTS if k != "zero")
        or not 0 <= check["final"] < check["initial"] < math.inf
        or any(check[k] != v for k, v in cfg["wiring"].items())
        or parity["greedy_identical"] is not True
        or not 0 <= parity["max_logp_error"] <= cfg["parity"]["logp_max_absolute_error"]
    ):
        raise ValueError("Incomplete validation run or failed baseline parity")
    language = {p: worker.language(data.source.path(p).parent, stamp, p, cfg) for p in worker.PARTS}
    if {k: worker.alignment(v) for k, v in language.items()} != record["alignment"]:
        raise ValueError("Unmatched text after marker removal")
    training(root, record, cfg, language["train"])
    panels = worker.baseline.scenarios(language["val"])
    for arm in worker.OUTPUTS:
        name = arm + ".npz"
        arrays = data.audio.load(root / name, record["outputs"][name])
        batch.decoded.validate_grid(arrays, cfg, False)
        if positions(panels, arrays["lengths"], cfg, arm == "zero") != record["positions"][arm]:
            raise ValueError("Intervention at the wrong prompt or cache position")
        if arm == "zero":
            repeat = batch.repeated(arrays, cfg, [p["candidates"].shape[1] for p in panels])
    return repeat


def checked(run):
    record = job.outputs(run)
    if ps.committed(job.PLAN) != data.source.read(batch.PLAN)["source"]["reft"]:
        raise ValueError("Unrecognized intervention plan")
    repeat = verify(job.folder(run), record, data.frozen())
    return record | {"batch_repeat": repeat, "bindings": batch.bindings()}


def freeze(run):
    if job.PRED.exists() or job.RESULT.exists():
        raise FileExistsError("Validation already recorded")
    record = checked(run)
    write_once(job.PRED, record)
    print("sealed", run, len(record["outputs"]), record["crosses"])


def score():
    saved = data.source.read(job.PRED)
    if saved != checked(saved["job"]):
        raise ValueError("Changed delivery-conditioned grids")
    panel, packet, grids = batch.scoring_data(saved, job)
    result = outcomes.score(panel, packet, grids, saved["interaction_rms"])
    repeat = batch.sensitivity(panel, packet, grids["zero"], result["arms"]["zero"])
    return {
        "plan": ps.committed(job.PLAN),
        "predictions": ps.committed(job.PRED),
        "scorer": ps.committed(job.REPORT),
        "cohort": job.CFG["cohort"]["val"],
        "interaction_rms": saved["interaction_rms"],
        "zero": saved["batch_repeat"] | repeat,
        "scope": "reused_validation_only",
        **result,
    }


def main():
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--freeze")
    task.add_argument("--score", action="store_true")
    task.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.freeze:
        freeze(args.freeze)
        return
    result = score()
    if args.score:
        write_once(job.RESULT, result)
    elif data.source.read(job.RESULT) != result:
        raise ValueError("Changed validation scores")
    print("scored" if args.score else "verified", len(result["arms"]), result["gate"]["passed"])


if __name__ == "__main__":
    main()
