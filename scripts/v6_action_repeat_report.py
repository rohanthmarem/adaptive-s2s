import argparse

import torch

from scripts import v6_reply_batch_audit as batch
from scripts.v6_nv_hold import write_once

decoded = batch.decoded
job = decoded.job
worker = job.worker
ps = job.ps
data = job.data
STOP = data.PLAN.with_name("action_seed_equality_stop.json")
PRED = data.PLAN.with_name("action_repeat_predictions.json")
RESULT = data.PLAN.with_name("action_repeat_validation.json")
REPORT = data.HERE.with_name("v6_action_repeat_report.py")


def verify(root, record, plan, stamp, sizes):
    try:
        decoded.audit(root, record, plan, stamp)
    except ValueError as error:
        if str(error) != "Unexpected validation grid or inconsistent zero control":
            raise
    else:
        raise ValueError("Expected the retained equality failure")
    cfg = worker.settings(plan, stamp)
    for arm in worker.OUTPUTS:
        name = arm + ".npz"
        arrays = data.audio.load(root / name, record["outputs"][name])
        decoded.validate_grid(arrays, cfg, False)
        if arm == "zero":
            repeat = batch.repeated(arrays, cfg, sizes)
    if not repeat["unequal_to_first"]:
        raise ValueError("Expected the recorded disabled drift")
    return repeat


def checked(run):
    failure = data.source.read(STOP)
    spec = data.source.read(batch.PLAN)
    if (
        failure["job"] != run
        or failure["plan"] != ps.committed(data.PLAN)
        or failure["checker"] != ps.committed(job.REPORT)
        or spec["source"]["action_seed_trial"] != failure["completed"]
        or spec["source"]["original_scoring"] != failure["checker"]
    ):
        raise ValueError("Only the original rejected run is eligible")
    root = job.folder(run)
    if (
        ps.digest(root / "source.json") != failure["source"]
        or ps.digest(root / "complete.json") != failure["completed"]
    ):
        raise ValueError("Original run bytes changed")
    record = job.outputs(run)
    plan, stamp = data.settings(), data.frozen()
    cfg = worker.settings(plan, stamp)
    val = worker.native.load(data.source.path("val").parent, stamp["files"]["val"], "val", cfg)
    sizes = [p["candidates"].shape[1] for p in worker.scenarios(val)]
    repeat = verify(root, record, plan, stamp, sizes)
    if any(failure[k] != v for k, v in repeat.items() if k in failure):
        raise ValueError("Batch effects no longer match the prior failure")
    return record | {
        "batch_repeat": repeat,
        "bindings": batch.bindings() | {str(p): ps.committed(p) for p in [REPORT, STOP]},
    }


def freeze(run):
    if PRED.exists() or RESULT.exists():
        raise FileExistsError("Batch audit already locked")
    record = checked(run)
    write_once(PRED, record)
    print("sealed", run, len(record["outputs"]), record["batch_repeat"])


def score():
    saved = data.source.read(PRED)
    if saved != checked(saved["job"]):
        raise ValueError("Validation receipts changed")
    panel, packet, grids = batch.scoring_data(saved, job)
    results = {k: decoded.metrics(panel, packet, grid) for k, grid in grids.items()}
    if any(r["language"]["pairs"] != 16 or r["language"]["targets"] != 9 for r in results.values()):
        raise ValueError("Missing validation contrast")
    repeat = batch.sensitivity(panel, packet, grids["zero"], results["zero"])
    return {
        "plan": ps.committed(batch.PLAN),
        "original_plan": ps.committed(data.PLAN),
        "failed_check": ps.committed(STOP),
        "predictions": ps.committed(PRED),
        "scorer": ps.committed(REPORT),
        "cohort": data.CFG["cohort"]["val"],
        "arms": results,
        "gate": decoded.gate(results),
        "zero": saved["batch_repeat"] | repeat,
        "scope": "post_hoc_reused_validation_only_after_failed_equality",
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
        write_once(RESULT, result)
    elif data.source.read(RESULT) != result:
        raise ValueError("Changed validation scores")
    print("scored" if args.score else "verified", len(result["arms"]), result["gate"]["passed"])


if __name__ == "__main__":
    main()
