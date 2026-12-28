import argparse
import json
import math
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path

import torch

from scripts import v6_resolution_gpu as worker
from scripts import v6_study_job as remote
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

PLAN = Path("experiments/encoder_v6/resolution_plan.json")
INPUTS = PLAN.with_name("resolution_inputs.json")
LOCK = PLAN.with_name("resolution_weights.json")
ROOT = Path("out/encoder_v6/resolution")
PROGRAM = "v6_resolution_gpu.py"
MODULES = ("streaming_affect", "resolution", "resolution_loss")
ARMS = ("ordered", "mean", "shuffled")


def design():
    p = committed(PLAN)
    if any(digest(Path(k)) != v for k, v in p["pins"].items()) or tuple(p["conditions"]) != ARMS:
        raise ValueError("Modified protocol dependencies")
    return p


def index_rows(plan):
    src = plan["source"]
    root = Path(src["path"])
    index = root / "ssl.json"
    if digest(index) != src["sha"]:
        raise ValueError("Wrong pretraining index")
    catalog = json.loads(index.read_bytes())
    secs = catalog["seconds"]
    if (
        catalog["version"] != "window64-centred-teachers-projection96-1"
        or catalog["teacher"] != src["teacher"]
        or catalog["wavlm"] != src["wavlm"]
        or set(secs) != set(src["collections"])
        or not math.isclose(
            math.fsum(secs.values()), src["windows"] * src["seconds_per_window"], abs_tol=1e-5
        )
    ):
        raise ValueError("Unexpected pretraining bank")
    rows = catalog["shards"]
    worker.validate_index(plan, rows)
    for row in rows:
        worker.shard(root / row["path"], src["inputs"], row)
    return rows


def code():
    return [
        Path("scripts") / PROGRAM,
        *(Path("src/adaptive_s2s") / (mod + ".py") for mod in MODULES),
    ]


def code_hashes():
    return {
        p.as_posix(): digest(p)
        for p in [
            *code(),
            Path("scripts/run_v6_resolution.py"),
            Path("scripts/v6_study_job.py"),
            Path("scripts/run_v6_colab.py"),
        ]
    }


def seal_inputs():
    plan = design()
    rows = index_rows(plan)
    model = worker.prepared_base(Path(plan["baseline"]["path"]), plan)
    state = worker.state_digest(model.state_dict())
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "parent.pt"
    if not path.exists():
        temp = ROOT / "pending" / path.name
        temp.parent.mkdir(exist_ok=True)
        torch.save({"config": asdict(model.cfg), "weights": model.state_dict()}, temp)
        temp.replace(path)
    export = digest(path)
    del model
    if set(torch.load(path, map_location="cpu", weights_only=True)) != {"config", "weights"}:
        raise ValueError("Non-model metadata in export")
    stripped = worker.prepared_base(path, plan, export=export)
    if worker.state_digest(stripped.state_dict()) != state:
        raise ValueError("Base export differs from release")
    lock = {
        "plan": digest(PLAN),
        "code": code_hashes(),
        "export": export,
        "state": state,
        "shards": rows,
        "windows": sum(item["examples"] for item in rows),
    }
    write_once(INPUTS, lock)
    print(len(rows), lock["windows"], digest(INPUTS), flush=True)


def sources():
    plan = design()
    verify = committed(INPUTS)
    if verify["plan"] != digest(PLAN) or verify["code"] != code_hashes():
        raise ValueError("Changed run or code")
    src = plan["source"]
    rows = verify["shards"]
    worker.validate_index(plan, rows)
    paths = {p.name: p for p in (PLAN, INPUTS, ROOT / "parent.pt", Path("scripts") / PROGRAM)}
    paths.update({p.relative_to("src").as_posix(): p for p in code()[1:]})
    files = {k: digest(path) for k, path in paths.items()}
    if verify["export"] != files["parent.pt"] or verify["windows"] != src["windows"]:
        raise ValueError("Inconsistent lock")
    for item in rows:
        name = item["path"]
        if name in paths:
            raise ValueError("Ambiguous upload")
        paths[name] = Path(src["path"]) / name
        files[name] = item["sha256"]
    return paths, files


def command(folder, target, files, manifest, program=PROGRAM):
    cmd = remote.assemble(
        folder,
        target,
        "resolution",
        program,
        files,
        manifest,
        timeout=json.loads(PLAN.read_bytes())["optimizer"]["clock_cap_s"],
    )
    start = cmd.index("--download")
    end = cmd.index("--download-on-fail")
    if cmd[start + 1 : end] != [f"/content/results:{target}"]:
        raise ValueError("Unrecognized result layout")
    result = ["receipt.json", *(k + ".pt" for k in ARMS)]
    args = [
        item
        for name in result
        for item in ("--download", f"/content/results/{name}:{target}/{name}")
    ]
    return cmd[:start] + args + cmd[end:]


def manifest(job, files):
    return {"job": job, "files": files, "gpu": "T4", "purpose": "frame_resolution"}


def launch(preview):
    if not preview and LOCK.exists():
        raise ValueError("Fixed features already frozen")
    job = uuid.uuid4().hex
    files, hashes = sources()
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        dest = folder / "preview" if preview else ROOT / job
        cmd = command(folder, dest, files, manifest(job, hashes))
        print(
            job,
            cmd.count("--upload"),
            cmd.count("--download"),
            sum(p.stat().st_size for p in files.values()),
            flush=True,
        )
        if not preview:
            remote.execute(cmd)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser()
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--preview", action="store_true")
    action.add_argument("--launch", action="store_true")
    args = cli.parse_args()
    if args.prepare:
        seal_inputs()
    else:
        launch(args.preview)
