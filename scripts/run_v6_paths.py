import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from scripts.run_v6_colab import MAX_PART, notebook_entry, verify_download
from scripts.run_v6_nv import GROWTH, ROOT, WORK, sources
from scripts.v6_cache import digest

DESIGN = GROWTH.with_name("nv_paths.json")
CONFIG = json.loads(DESIGN.read_bytes())
STUDIES = WORK / "paths"


def files():
    lock = GROWTH.with_name("nv_selected.json")
    parent = CONFIG["parent"]
    prior = CONFIG["parent_ref"]
    plan = json.loads(lock.read_bytes())
    initial = WORK / "studies" / prior["job"] / (parent + ".pt")
    if (
        digest(lock) != CONFIG["prior_lock"]
        or plan["selected"] != parent
        or plan["checkpoints"][parent] != prior
        or digest(initial) != prior["sha"]
    ):
        raise ValueError("Unexpected initial weights")
    data, shards, common = sources([parent])
    names = {
        parent + ".pt": initial,
        DESIGN.name: DESIGN,
        "v6_paths_gpu.py": ROOT / "scripts/v6_paths_gpu.py",
        "adaptive_s2s/attribute_paths.py": ROOT / "src/adaptive_s2s/attribute_paths.py",
    }
    if (
        list(data) != CONFIG["input_phases"]
        or set(names) & set(common)
        or any(p.stat().st_size > MAX_PART for p in names.values())
    ):
        raise ValueError("Invalid upload layout")
    return data, shards, common | names


def receipt(job, data, common):
    if re.fullmatch("[a-f0-9]{32}", job) is None:
        raise ValueError("Unexpected run ID")
    return {
        "job": job,
        "data": data,
        "files": {k: digest(v) for k, v in common.items()},
    }


def verify(job):
    data, _, common = files()
    expected = receipt(job, data, common)
    target = STUDIES / job
    verify_download(target, job)
    request = target / "request.json"
    if json.loads(request.read_bytes()) != expected:
        raise ValueError("Changed study manifest")
    outputs = json.loads((target / "complete.json").read_bytes())["outputs"]
    if set(outputs) != {
        p + suffix for p in CONFIG["paths"] for suffix in (".pt", ".json", "_dev.npz")
    }:
        raise ValueError("Unexpected output files")
    counts = set()
    reports = {}
    for name in CONFIG["paths"]:
        report = json.loads((target / (name + ".json")).read_bytes())
        counts.add(report["trainable"])
        if (
            report["path"] != name
            or report["request"] != digest(request)
            or not 0 <= report["reload_error"] < 1.0e-5
            or len(counts) != 1
        ):
            raise ValueError("Mismatched capacity or incomplete training")
        reports[name] = report
    return reports, outputs


def run(temp, preview):
    data, shards, common = files()
    job = uuid.uuid4().hex
    plan = receipt(job, data, common)
    print(
        "paths",
        CONFIG["paths"],
        "parts",
        len(shards),
        "MiB",
        round(sum(p.stat().st_size for p in (shards | common).values()) / 2**20, 1),
        flush=True,
    )
    if preview:
        return
    target = STUDIES / job
    target.mkdir(parents=True)
    request = target / "request.json"
    request.write_text(json.dumps(plan, indent=2) + "\n")
    entry = notebook_entry(temp, common["v6_paths_gpu.py"])
    command = [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--gpu",
        "T4",
        "--session",
        "paths-" + job[:8],
    ]
    uploaded = {}
    for name, local in (common | {"request.json": request} | shards).items():
        if "/" in name:
            path = temp / name
            path.parent.mkdir(exist_ok=True)
            shutil.copyfile(local, path)
            local, name = path.parent, path.parent.name
        uploaded[name] = local
    for name, local in uploaded.items():
        command.extend(["--upload", f"{local}:/content/{name}"])
    command.extend(
        [
            "--download",
            f"/content/results:{target}",
            "--download-on-fail",
            "--timeout",
            "3600",
            str(entry),
            "--",
            "--job",
            job,
        ]
    )
    env = os.environ | {
        "COLAB_CLI_ASSIGN_RETRIES": "0",
        "COLAB_CLI_REQUEST_TIMEOUT": "120",
        "PYTHONUNBUFFERED": "1",
    }
    print("study", job, flush=True)
    subprocess.run(command, env=env, check=True)
    verify(job)
    print("verified", job, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--preview", action="store_true")
    opts = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp), opts.preview)
