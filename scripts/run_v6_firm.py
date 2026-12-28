import argparse
import json
import math
import re
import tempfile
import uuid
from pathlib import Path

import numpy as np

from scripts import v6_firm_gpu as gpu
from scripts import v6_firm_source as source
from scripts import v6_prosem as ps
from scripts.v6_study_job import assemble, execute

WORKER = Path("scripts/v6_firm_gpu.py")
DESIGN = source.DESIGN
PLAN = source.PLAN
ROOT = source.ROOT
REGISTERED = DESIGN.with_name("firm_inputs.json")
SEAL = DESIGN.with_name("firm_render.json")


def result(job):
    if not re.fullmatch("[a-f0-9]{32}", job):
        raise ValueError("Invalid job id")
    return ROOT / "runs" / job


def inspect(folder, rows, renders):
    gpu.validate(rows, PLAN)
    if len(renders) != len(rows):
        raise ValueError("Incomplete capture")
    seen = set()
    for row, expected in zip(rows, renders, strict=True):
        path = folder / gpu.wave_name(row["ordinal"])
        if path.is_symlink() or not path.is_file() or ps.digest(path) != expected["file"]:
            raise ValueError("Changed audio bytes")
        with path.open("rb") as f:
            signal = np.load(f, allow_pickle=False)
            if f.read(1):
                raise ValueError("Trailing waveform bytes")
        observed = gpu.observe(row, signal, expected["rate"], seen)
        if observed | {"file": ps.digest(path)} != expected:
            raise ValueError("Inconsistent rendering receipt")
    return {"rows": len(seen), "samples": sum(r["samples"] for r in renders), "rate": 24000}


def prepare(job):
    expected = ps.checked(REGISTERED, ps.committed(REGISTERED))
    if expected != source.summary():
        raise ValueError("Synthesis manifest mismatch")
    path = source.inputs()
    rows = json.loads(path.read_bytes())
    gpu.validate(rows, PLAN)
    files = {"v6_firm_gpu.py": WORKER, "plan.json": DESIGN, "utterances.json": path}
    hashes = {k: ps.digest(v) for k, v in files.items()}
    if (
        hashes["v6_firm_gpu.py"] != ps.committed(WORKER)
        or hashes["utterances.json"] != expected["projected_sha256"]
    ):
        raise ValueError("Unbound worker or text")
    return files, {
        "job": job,
        "study": "firm",
        "files": hashes,
        "runner": ps.committed(Path("scripts/run_v6_firm.py")),
        "launcher": ps.committed(Path("scripts/v6_study_job.py")),
        "entry": ps.committed(Path("scripts/run_v6_colab.py")),
        "inputs": ps.committed(REGISTERED),
    }


def verified(job):
    files, manifest = prepare(job)
    target = result(job)
    raw = target / "request.json"
    if json.loads((ROOT / "launch.json").read_bytes()) != {"job": job, "sha256": ps.digest(raw)}:
        raise ValueError("Unregistered synthesis attempt")
    if json.loads(raw.read_bytes()) != manifest:
        raise ValueError("Wrong rendering request")
    folder = target / "results" if (target / "results").is_dir() else target
    path = folder / "complete.json"
    report = json.loads(path.read_bytes())
    runtime = report["runtime"]
    spec = PLAN["versions"]
    if (
        report["job"] != job
        or report["request"] != ps.digest(raw)
        or not 0 < report["load_seconds"] < report["seconds"] <= PLAN["host"]["seconds"]
        or not math.isfinite(report["peak"])
        or report["peak"] <= 0
        or runtime["revision"] != PLAN["model"]["revision"]
        or runtime["wheel"] != spec["sha"]
        or runtime["gpu"] not in ("Tesla T4", "NVIDIA T4")
        or any(runtime[k] != spec[k] for k in ["accelerate", "transformers"])
    ):
        raise ValueError("Rendering runtime mismatch")
    renders = report["renders"]
    rows = json.loads(files["utterances.json"].read_bytes())
    summary = inspect(folder, rows, renders)
    evidence = {
        "request": report["request"],
        "complete": ps.digest(path),
        "job": job,
        "runtime": runtime,
        "seconds": report["seconds"],
        "load_seconds": report["load_seconds"],
        "peak": report["peak"],
        **summary,
    }
    return folder, evidence


def launch(preview):
    job = uuid.uuid4().hex
    files, manifest = prepare(job)
    config = PLAN["versions"]
    packages = [
        "transformers==" + config["transformers"],
        "accelerate==" + config["accelerate"],
        "einops",
        "sox",
        "onnxruntime",
        "librosa",
        "soundfile",
    ]
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        target = temp / "preview" if preview else result(job)
        cmd = assemble(
            temp,
            target,
            "firm",
            WORKER.name,
            files,
            manifest,
            gpu=PLAN["host"]["gpu"],
            timeout=PLAN["host"]["seconds"],
            packages=packages,
        )
        signature = ps.digest(target / "request.json")
        cmd += ["--source", signature]
        if preview:
            import shutil

            folder = temp / "preview"
            for name, path in files.items():
                shutil.copy(path, folder / name)
            gpu.request(folder, job, signature)
            print(
                "checked", sorted(files), len(json.loads((folder / "utterances.json").read_bytes()))
            )
            return
        with (ROOT / "launch.json").open("x") as ticket:
            json.dump({"job": job, "sha256": signature}, ticket)
        print("study firm", job, flush=True)
        execute(cmd)
    print("verified", verified(job)[1])


def seal(job):
    _, evidence = verified(job)
    ps.write_json(SEAL, evidence)
    print("locked", evidence["rows"], evidence["samples"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--preview", action="store_true")
    actions.add_argument("--launch", action="store_true")
    actions.add_argument("--freeze", metavar="JOB")
    args = parser.parse_args()
    if args.freeze:
        seal(args.freeze)
    else:
        launch(args.preview)
