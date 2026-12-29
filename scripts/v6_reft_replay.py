import argparse
import json
import math
from pathlib import Path

import torch

from scripts import v6_reft_draws as draws
from scripts import v6_thinking_reft_report as parent

job, ps, batch = parent.job, parent.ps, parent.batch
HERE = Path("scripts/v6_reft_replay.py")
DRAW = Path("scripts/v6_reft_draws.py")
DESIGN = job.PLAN.with_name("thinking_reft_replay_plan.json")
REFUSAL = DESIGN.with_name("thinking_reft_initialization_stop.json")
SOURCE = DESIGN.with_name("thinking_reft_linux_draws.json")
PRED = DESIGN.with_name("thinking_reft_replay_predictions.json")
RESULT = DESIGN.with_name("thinking_reft_replay_validation.json")


def document(path):
    if path.is_symlink():
        raise ValueError("Unexpected link")

    def unique(fields):
        if len(dict(fields)) != len(fields):
            raise ValueError("Duplicate field")
        return dict(fields)

    value = json.loads(path.read_bytes(), object_pairs_hook=unique)
    if type(value) is not dict:
        raise ValueError("Expected an object")
    return value


PLAN, STOP = document(DESIGN), document(REFUSAL)


def plan():
    if (
        PLAN["registered_job"] != STOP["job"]
        or PLAN["evidence"] != STOP["summary"]
        or PLAN["initialization"]["expected"] != STOP["diagnosis"]["registered_initial_hash"]
        or PLAN["initialization"]["version"] != STOP["diagnosis"]["registered_torch"]
        or PLAN["initialization"]["seed"] != job.CFG["training"]["seed"]
        or PLAN["initialization"]["maximum_host_abs_error"] != 1e-6
        or PLAN["initialization"]["minimum_distinct_host_elements"] != 1
        or STOP["frozen"] is not False
        or STOP["scored"] is not False
        or PLAN["promote"] is not False
        or PLAN["no_repeat_training"] is not True
        or job.CFG["intervention"]["shapes"] != {k: list(v) for k, v in draws.SHAPES.items()}
        or any(ps.committed(Path(key)) != value for key, value in PLAN["pins"].items())
        or ps.committed(job.PLAN) != document(batch.PLAN)["source"]["reft"]
    ):
        raise ValueError("Replay does not cover the registered run")
    return PLAN


def unpack(sample, recipe, record):
    expected = recipe["expected"]
    if (
        set(sample) != {"same", "version", "before", "raw", "file", "platform", "seed"}
        or sample["same"] is not True
        or sample["platform"] != "x86_64"
        or sample["file"] != ps.digest(DRAW)
        or type(sample["seed"]) is not int
        or sample["seed"] != recipe["seed"]
        or record["wiring"]["before"] != expected
        or sample["before"] != expected
        or record["versions"]["torch"] != recipe["version"]
        or sample["version"] != recipe["version"]
        or type(sample["raw"]) is not str
        or len(sample["raw"]) != 2 * recipe["blob"]["bytes"]
    ):
        raise ValueError("Draw recipe, trainer version or hash mismatch")
    raw = bytes.fromhex(sample["raw"])
    parts = {}
    start = 0
    for name, shape in draws.SHAPES.items():
        end = start + 4 * math.prod(shape)
        parts[name] = raw[start:end]
        start = end
    if len(raw) != start or draws.digest(parts) != expected:
        raise ValueError("CPU initialization does not reproduce the training hash")
    return {
        k: torch.frombuffer(bytearray(v), dtype=torch.float32).reshape(draws.SHAPES[k])
        for k, v in parts.items()
    }


def consistency(remote, recipe, record):
    differences = {}
    digests = set()
    cfg = job.CFG["intervention"] | job.CFG["backbone"]
    for arm in parent.worker.ARMS:
        edit = parent.worker.PromptEdit(
            arm,
            cfg["layer"],
            cfg["pad"],
            torch.zeros(cfg["embedding_dimension"]),
            cfg["rank"],
            recipe["seed"],
        )
        params = dict(edit.named_parameters())
        if set(params) != set(remote):
            raise ValueError("Different intervention parameters")
        digests.add(parent.hashes.model_hash(edit))
        discrepancy = {}
        for name, original in params.items():
            error = (original.detach().double() - remote[name].double()).abs()
            if not torch.isfinite(error).all() or error.max() > recipe["maximum_host_abs_error"]:
                raise ValueError("Unexpected difference in the initialization")
            discrepancy[name] = {
                "maximum": float(error.max()),
                "count": int(torch.count_nonzero(error)),
            }
        if differences and differences != discrepancy:
            raise ValueError("Draw differences depend on the intervention")
        differences = discrepancy
        edit.load_state_dict(remote | {"anchor": edit.anchor}, strict=True)
        if (
            parent.hashes.model_hash(edit) != record["wiring"]["before"]
            or record["arms"][arm]["trained"] == record["wiring"]["before"]
        ):
            raise ValueError("Trainer weights do not start and end as recorded")
    if (
        len(digests) != 1
        or sum(x["count"] for x in differences.values()) < recipe["minimum_distinct_host_elements"]
        or differences["write"]["count"]
    ):
        raise ValueError("Missing shared initialization evidence")
    return {
        "status": "exact_trainer_draws_and_checked_local_replay",
        "difference": differences,
        "remote": record["wiring"]["before"],
        "local": digests.pop(),
    }


def verify(root, record, manifest, sample, recipe):
    remote = unpack(sample, recipe, record)
    proof = consistency(remote, recipe, record)
    local_expectations = record | {"wiring": record["wiring"] | {"before": proof["local"]}}
    repeats = parent.verify(root, local_expectations, manifest)
    return proof, repeats


def checked():
    spec = plan()
    run = spec["registered_job"]
    root = job.folder(run)
    if any(
        (root / name).is_symlink() or ps.digest(root / name) != sha
        for name, sha in spec["evidence"].items()
    ):
        raise ValueError("Unrecognized training receipt")
    pins = {str(path): ps.committed(path) for path in (HERE, DRAW, DESIGN, REFUSAL, SOURCE)}
    record = job.outputs(run)
    proof, repeats = verify(
        root, record, parent.data.frozen(), document(SOURCE), spec["initialization"]
    )
    if (
        proof["local"] != STOP["diagnosis"]["diagnostic_initial_hash"]
        or str(torch.__version__) != STOP["diagnosis"]["diagnostic_torch"]
    ):
        raise ValueError("The original local initialization changed")
    return record | {
        "initialization_replay": proof,
        "batch_repeat": repeats,
        "bindings": batch.bindings() | pins,
    }


def score():
    saved = document(PRED)
    if saved != checked():
        raise ValueError("Changed replay predictions")
    panel, packet, grids = batch.scoring_data(saved, job)
    result = parent.outcomes.score(panel, packet, grids, saved["interaction_rms"])
    repeat = batch.sensitivity(panel, packet, grids["zero"], result["arms"]["zero"])
    return {
        "plan": ps.committed(job.PLAN),
        "replay": ps.committed(DESIGN),
        "initial_failure": ps.committed(REFUSAL),
        "predictions": ps.committed(PRED),
        "scorer": ps.committed(HERE),
        "cohort": job.CFG["cohort"]["val"],
        "interaction_rms": saved["interaction_rms"],
        "initialization_replay": saved["initialization_replay"],
        "zero": saved["batch_repeat"] | repeat,
        "scope": "reused_validation_only",
        **result,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("freeze", "score", "verify"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if job.PRED.exists() or job.RESULT.exists():
        raise FileExistsError("Unexpected successful first verification")
    if args.command == "freeze":
        if PRED.exists() or RESULT.exists():
            raise FileExistsError("Already recorded")
        record = checked()
        parent.write_once(PRED, record)
        print("sealed", record["job"], len(record["outputs"]), record["crosses"])
        return
    result = score()
    if args.command == "score":
        parent.write_once(RESULT, result)
    elif document(RESULT) != result:
        raise ValueError("Changed validation results")
    print(args.command, len(result["arms"]), result["gate"]["passed"])


if __name__ == "__main__":
    main()
