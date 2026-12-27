import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import numpy as np

from scripts import run_v6_paths as paths
from scripts import v6_nv_hold as held
from scripts import v6_paths_report as selection
from scripts import v6_slue_data as interviews
from scripts.run_v6_colab import notebook_entry, uploads
from scripts.run_v6_nv import ROOT, SPEC, WORK, sources
from scripts.v6_cache import digest

RUNS = WORK / "transfer"
PROGRAM = "v6_attribute_gpu.py"


def strip(source, entry, dest):
    if digest(source) != entry["sha"]:
        raise ValueError("Changed acoustic archive")
    with np.load(source) as z:
        x, ticks = z["x"], z["ticks"]
    n, m = entry["clips"], entry["ticks"]
    if (
        x.shape != (4 * m, 42)
        or not np.isfinite(x).all()
        or ticks.shape != (n,)
        or ticks.dtype.kind not in "iu"
        or int(ticks.sum()) != m
        or np.any(ticks <= 0)
    ):
        raise ValueError("Mismatched acoustic timing")
    np.savez(dest, x=x, ticks=ticks)
    return {"sha": digest(dest), "name": dest.name, "clips": n, "ticks": m}


def check(directory, plan):
    raw = directory / "request.json"
    receipt = json.loads((directory / "complete.json").read_bytes())
    outputs = receipt["outputs"]
    if (
        json.loads(raw.read_bytes()) != plan
        or receipt["job"] != plan["job"]
        or receipt["request"] != digest(raw)
        or set(outputs) != {s + ".npz" for s in plan["splits"]}
    ):
        raise ValueError("No complete study for this request")
    for key, split in plan["splits"].items():
        path = directory / (key + ".npz")
        if digest(path) != outputs[path.name]:
            raise ValueError("Changed outcome")
        count = sum(part["clips"] for part in split["shards"])
        with np.load(path) as z:
            if set(z.files) != set(split["arms"]):
                raise ValueError("Missing or extra predictor")
            for name in split["arms"]:
                values = z[name]
                if values.shape != (count, 3) or not np.isfinite(values).all():
                    raise ValueError("Invalid interview forecasts")
    return outputs


def common_sources():
    chosen = json.loads(selection.RESULT.read_bytes())
    if (
        chosen["protocol"] != digest(paths.DESIGN)
        or chosen["transfer"] != digest(selection.SLUE)
        or chosen["scorer"] != digest(Path(selection.__file__))
        or chosen["selected"]
        != selection.select(
            {key: arm["score"] for key, arm in chosen["all"]["arms"].items()}
        )
    ):
        raise ValueError("Selection has changed")
    lock = json.loads(held.LOCK.read_bytes())
    if digest(held.LOCK) != paths.CONFIG["prior_lock"] or lock["report"] != digest(
        held.DEV
    ):
        raise ValueError("Initial selection has changed")
    base = sources(list(SPEC["arms"]))[2]
    base.update(
        {
            PROGRAM: ROOT / "scripts" / PROGRAM,
            "v6_paths_gpu.py": ROOT / "scripts/v6_paths_gpu.py",
            "adaptive_s2s/attribute_paths.py": ROOT
            / "src/adaptive_s2s/attribute_paths.py",
            paths.DESIGN.name: paths.DESIGN,
        }
    )
    snapshots = {}
    for key, ref in lock["checkpoints"].items():
        path = WORK / "studies" / ref["job"] / (key + ".pt")
        if digest(path) != ref["sha"]:
            raise ValueError("Initial checkpoint mismatch")
        snapshots[key] = path
    for key in paths.CONFIG["paths"]:
        path = paths.STUDIES / chosen["job"] / (key + ".pt")
        if digest(path) != chosen["outputs"][path.name]:
            raise ValueError("Continuation checkpoint mismatch")
        snapshots[key] = path
    if digest(snapshots[chosen["selected"]]) != chosen["selected_sha"]:
        raise ValueError("Different transfer weights")
    for key, path in snapshots.items():
        name = "partial12.pt" if key == "partial12" else "fit_" + key + ".pt"
        if name in base:
            raise ValueError("Overlapping snapshot name")
        base[name] = path
    return base


def manifests():
    acoustic = interviews.load_index()
    index, _ = held.inputs()
    if acoustic["frontend"] != digest(ROOT / "src/adaptive_s2s/causal_prosody.py"):
        raise ValueError("Different acoustic extractor")
    return {
        "slue": (
            interviews.PACKS,
            interviews.INDEX,
            acoustic["shards"],
            list(SPEC["arms"]) + paths.CONFIG["paths"],
        ),
        "nv": (
            held.PACK,
            held.PACK / "index.json",
            index["shards"],
            [paths.CONFIG["parent"], *paths.CONFIG["paths"]],
        ),
    }


def prepare(folder, job):
    if re.fullmatch("[a-f0-9]{32}", job) is None:
        raise ValueError("Invalid study ID")
    common = common_sources()
    plan = {
        "job": job,
        "program": digest(Path(__file__)),
        "selection": digest(selection.RESULT),
        "protocol": digest(selection.SLUE),
        "batch": 32,
        "files": {k: digest(p) for k, p in common.items()},
        "splits": {},
    }
    for role, (base, index, parts, arms) in manifests().items():
        section = {"partition": digest(index), "arms": arms, "shards": []}
        for i, entry in enumerate(parts):
            source = base / entry.get("name", entry.get("file"))
            path = folder / f"{role}_{i:03}.npz"
            section["shards"].append(strip(source, entry, path))
            common[path.name] = path
        plan["splits"][role] = section
    return plan, common


def verify(job):
    with tempfile.TemporaryDirectory() as raw:
        plan, _ = prepare(Path(raw), job)
        outputs = check(RUNS / job, plan)
        return plan, outputs


def command(temp, files, plan, target):
    job = plan["job"]
    entry = notebook_entry(temp, files[PROGRAM])
    cmd = [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--gpu",
        "T4",
        "--session",
        "attr-" + job[:8],
        "--pip",
        "praat-parselmouth==0.4.7",
    ]
    send = {}
    for name, path in files.items():
        if "/" in name:
            dest = temp / name
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, dest)
            send[dest.parent.name] = dest.parent
        else:
            for part, filename in uploads(path, name, temp):
                send[filename] = part
    for name, path in send.items():
        cmd.extend(["--upload", f"{path}:/content/{name}"])
    return cmd + [
        "--download",
        f"/content/results:{target}",
        "--download-on-fail",
        "--timeout",
        "2400",
        str(entry),
        "--",
        "--job",
        job,
    ]


def launch(temp, preview):
    job = uuid.uuid4().hex
    plan, files = prepare(temp, job)
    print(
        "prepared",
        job,
        round(sum(p.stat().st_size for p in files.values()) / 2**20, 1),
        "MiB",
        flush=True,
    )
    target = RUNS / job
    if preview:
        target = temp / "preview"
    target.mkdir(parents=True)
    request = target / "request.json"
    request.write_text(json.dumps(plan, indent=2) + "\n")
    args = command(temp, files | {"request.json": request}, plan, target)
    if preview:
        print("uploads", args.count("--upload"))
        return
    env = os.environ | {
        "COLAB_CLI_ASSIGN_RETRIES": "0",
        "COLAB_CLI_REQUEST_TIMEOUT": "120",
        "PYTHONUNBUFFERED": "1",
    }
    subprocess.run(args, env=env, check=True)
    check(target, plan)
    print("verified", job, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    with tempfile.TemporaryDirectory() as folder:
        launch(Path(folder), parser.parse_args().preview)
