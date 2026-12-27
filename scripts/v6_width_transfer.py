import argparse
import json
import re
import tempfile
from pathlib import Path

import numpy as np

from scripts import run_v6_attribute_transfer as transfer
from scripts import run_v6_nv_width as width
from scripts import v6_lego as calls
from scripts import v6_nv_width_report as report
from scripts import v6_slue_data as interviews
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once

DESIGN = width.DESIGN.with_name("width_transfer_plan.json")
COHORTS = {"lego": calls, "slue": interviews}


def protocol(plan=DESIGN):
    doc = json.loads(plan.read_bytes())
    if (
        doc["candidates"] != ["wide", "continued"]
        or doc["primary"]["difference"] != doc["candidates"]
        or any(
            digest(plan.with_name(k + ".json")) != v
            for k, v in doc["frozen_designs"].items()
        )
    ):
        raise ValueError("Changed transfers, models or scoring plan")
    return doc


def validate(array, size):
    if (
        size < 1
        or array.shape != (size, 3)
        or array.dtype.kind != "f"
        or not np.isfinite(array).all()
    ):
        raise ValueError("Invalid attribute estimates")


def read(path, index, hashes, n):
    with np.load(path, allow_pickle=False) as data:
        if (
            set(data.files) != {"index", "inputs", "pred"}
            or data["index"].shape != ()
            or data["inputs"].shape != ()
            or str(data["index"]) != index
            or json.loads(str(data["inputs"])) != hashes
        ):
            raise ValueError("Wrong cohort, model or feature version")
        values = data["pred"]
    validate(values, n)
    return values


def publish(path, array, index, hashes):
    validate(array, len(array))
    if path.exists():
        if not np.array_equal(array, read(path, index, hashes, len(array))):
            raise ValueError("Refusing to replace forecasts")
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        np.savez(
            staged, pred=array, index=index, inputs=json.dumps(hashes, sort_keys=True)
        )
        if not np.array_equal(array, read(staged, index, hashes, len(array))):
            raise ValueError("Incomplete write")
        path.hardlink_to(staged)


def check_seal(path, signature, freeze):
    if freeze:
        write_once(path, signature)
    if not path.is_file() or signature != json.loads(path.read_bytes()):
        raise ValueError("Seal all new predictions before scoring")


def selected():
    lock = json.loads(report.LOCK.read_bytes())
    receipt = lock["receipt"]
    job = receipt["job"]
    if (
        not re.fullmatch(r"[0-9a-f]{32}", job)
        or lock["plan"] != digest(width.DESIGN)
        or lock["phase"] != "dev"
        or lock["reader"] != digest(Path(report.__file__))
    ):
        raise ValueError("No matching development selection")
    files, request = width.prepare(job, receipt["execution"]["gpu"])
    root = width.RUNS / job
    if width.verify(root, request) != receipt:
        raise ValueError("Changed width checkpoints")
    return files, root, receipt


def model_inputs(arm, receipt):
    return {
        "fit_" + arm + ".pt": receipt["outputs"][arm + ".pt"],
        "width_selection": digest(report.LOCK),
        "protocol": digest(DESIGN),
        "implementation": digest(Path(__file__)),
    }


def restore(files, directory, arm):
    from scripts.v6_attribute_gpu import load
    from scripts.v6_nv_width_gpu import reconstruct

    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        for name, path in files.items():
            if "/" not in name:
                (root / name).symlink_to(path.resolve())
        trial = json.loads((root / "nv_paths.json").read_bytes())
        growth = json.loads((root / "nv_growth.json").read_bytes())
        parent = load(root, width.SPEC["parent"], trial, growth).eval()
        return reconstruct(parent, arm, width.SPEC, directory)


def cohort(name):
    data = COHORTS[name]
    config = protocol()
    index = digest(data.INDEX)
    reference = json.loads(DESIGN.with_name(name + "_predictions.json").read_bytes())
    if index != reference["index"]:
        raise ValueError("Original cohort membership changed")
    if name == "lego":
        parts = data.features()["shards"]
        count = config["secondary"]["lego"]["turns"]
    else:
        parts = data.load_index()["shards"]
        count = config["secondary"]["slue"]["clips"]
    if sum(part["clips"] for part in parts) != count:
        raise ValueError("Incomplete cohort")
    return data.ROOT, index, parts, count


def run(arm, name):
    from scripts.v6_attribute_gpu import predict

    folder, index, parts, n = cohort(name)
    files, directory, receipt = selected()
    hashes = model_inputs(arm, receipt)
    encoder = restore(files, directory, arm)
    arrays = []
    with tempfile.TemporaryDirectory() as temp:
        for part in parts:
            if name == "lego":
                path = folder / part["name"]
                source = part
            else:
                path = Path(temp) / part["file"]
                source = transfer.strip(interviews.PACKS / part["file"], part, path)
            arrays.append(predict(encoder, path, source, calls.PLAN["batch"], "cpu"))
            if name == "slue":
                path.unlink()
    out = folder / (arm + ".npz")
    values = np.concatenate(arrays)
    validate(values, n)
    publish(out, values, index, hashes)
    print(name, arm, n, digest(out), flush=True)


def sealed(name, freeze=False):
    folder, index, _, n = cohort(name)
    _, _, receipt = selected()
    path = DESIGN.with_name("width_" + name + "_predictions.json")
    manifest = {
        "index": index,
        "sources": {},
        "predictions": {},
        "selection": digest(report.LOCK),
        "plan": digest(DESIGN),
        "implementation": digest(Path(__file__)),
    }
    arrays = {}
    for arm in protocol()["candidates"]:
        out = folder / (arm + ".npz")
        hashes = model_inputs(arm, receipt)
        arrays[arm] = read(out, index, hashes, n).astype(np.float64)
        key = "fit_" + arm + ".pt"
        manifest["sources"][key] = hashes[key]
        manifest["predictions"][arm] = digest(out)
    if len(set(manifest["sources"].values())) != len(arrays):
        raise ValueError("Identical checkpoints")
    check_seal(path, manifest, freeze)
    return arrays, path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=COHORTS)
    parser.add_argument("action", choices=[*protocol()["candidates"], "freeze"])
    args = parser.parse_args()
    if args.action == "freeze":
        print(sealed(args.cohort, freeze=True)[1])
    else:
        run(args.action, args.cohort)
