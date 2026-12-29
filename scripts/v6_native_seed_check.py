import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from scripts import v6_native_code_data as data
from scripts import v6_prosem as ps
from scripts import v6_reply_reduction as audit

SPEC = ps.RESULTS / "native_seed_plan.json"
CHECK = ps.RESULTS / "native_seed_check.json"
PLAN = json.loads(SPEC.read_bytes())
RUNTIME = data.ROOT / "seed_t4"
CHANGED = ("run_v6_native_code.py", "v6_native_code_report.py")
FILES = (*CHANGED, "v6_native_seed.py", "v6_native_seed_check.py")


def validate(plan, meta, record, codes):
    if (
        meta["seed"] != plan["seed"]
        or meta["machine"] != "x86_64"
        or meta["shape"] != plan["shape"]
        or list(codes.shape) != plan["shape"]
        or codes.dtype != np.float32
        or not np.isfinite(codes).all()
        or record["job"] != plan["run"]
        or meta["torch"] != plan["torch"]
        or record["versions"]["torch"] != plan["torch"]
        or set(record["arms"]) != {"direct", "reverse", "original", "uniform"}
    ):
        raise ValueError("Initialization provenance does not match")
    computed = audit.hash_tensors([("codes", torch.from_numpy(codes))])
    found = {computed, meta["initial"], record["wiring"]["before"]}
    found.update(arm["initial"] for arm in record["arms"].values())
    if found != {plan["init"]}:
        raise ValueError("Unmatched initialization tensor")
    return computed


def bound_source(folder, plan, current, checks):
    if (
        ps.digest(folder / "complete.json") != plan["complete"]
        or ps.digest(folder / "source.json") != plan["source"]
        or set(current["checks"]) != set(checks)
        or any(checks[k] != v for k, v in current["checks"].items() if k not in CHANGED)
    ):
        raise ValueError("Expected the original run and unmodified prerequisites")
    return current | {"checks": checks}


def original_checks(current):
    result = dict(current["checks"])
    for file in CHANGED:
        content = subprocess.check_output(["git", "show", f"{PLAN['original']}:scripts/{file}"])
        result[file] = hashlib.sha256(content).hexdigest()
    return result


def verified(record, settings):
    path = RUNTIME / "codes.npy"
    marker = RUNTIME / "seed.json"
    planned = data.read(SPEC)
    if (
        planned != PLAN
        or settings["seed"] != planned["seed"]
        or planned["shape"] != [5, 8, settings["embedding_dimension"]]
        or record["source"] != planned["source"]
        or path.is_symlink()
        or marker.is_symlink()
    ):
        raise ValueError("Changed seed protocol")
    meta = json.loads(marker.read_bytes())
    if ps.digest(path) != meta["checksum"]:
        raise ValueError("Changed seed export")
    values = np.load(path, allow_pickle=False)
    initial = validate(planned, meta, record, values)
    return {
        "plan": ps.committed(SPEC),
        "job": record["job"],
        "initial": initial,
        "marker": ps.digest(marker),
        "independent": meta,
        "sources": {k: ps.committed(Path("scripts") / k) for k in FILES},
    }


def initial_hash(record, settings):
    proof = verified(record, settings)
    if data.read(CHECK) != proof:
        raise ValueError("Changed seed evidence")
    return proof["initial"]


def main(freeze):
    from scripts import run_v6_native_code as job
    from scripts import v6_native_code_gpu as gpu

    config = gpu.settings(data.protocol(), data.read(data.INPUTS))
    record = job.outputs(PLAN["run"])
    proof = verified(record, config)
    if freeze:
        if CHECK.exists() or job.PREDICTIONS.exists():
            raise FileExistsError("Already sealed")
        ps.write_json(CHECK, proof)
    elif data.read(CHECK) != proof:
        raise ValueError("Changed seed certificate")
    print("verified", proof["job"], proof["initial"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    main(parser.parse_args().freeze)
