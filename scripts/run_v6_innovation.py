import argparse
import json
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path

import torch

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import run_v6_resolution as predecessor
from scripts import v6_innovation_gpu as worker
from scripts import v6_study_job as remote
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

PLAN = Path("experiments/encoder_v6/innovation_plan.json")
INPUTS = PLAN.with_name("innovation_inputs.json")
LOCK = PLAN.with_name("innovation_training.json")
ROOT = Path("out/encoder_v6/innovation")
PROGRAM = "v6_innovation_gpu.py"
ARMS = worker.ARMS


def design():
    p = committed(PLAN)
    seed = p["initialization"]
    if (
        tuple(p["arms"]) != ARMS
        or seed["parents"] != ["continued", "wide"]
        or seed["anchor"] != "guided_medium232"
        or p["source"] != predecessor.design()["source"]
    ):
        raise ValueError("Incompatible initialization or pretraining bank")
    return p


def modules():
    return {
        **{
            p.name if p.parent.name == "scripts" else p.relative_to("src").as_posix(): p
            for p in predecessor.code()
        },
        PROGRAM: Path("scripts") / PROGRAM,
        "adaptive_s2s/innovation.py": Path("src/adaptive_s2s/innovation.py"),
    }


def allowlist(plan):
    return {
        PLAN.name,
        INPUTS.name,
        "wide.pt",
        "continued.pt",
        *modules(),
        *(f"ssl_{i:03d}.npz" for i in range(plan["source"]["shards"])),
    }


def parent_path(name):
    return Path("out/encoder_v6/release") / name / "encoder.pt"


def parent_digest(name):
    return committed(PLAN.with_name(f"release_{name}_dev.json"))["weights"]


def original(path, expected, width, layers, features):
    if path.is_symlink() or digest(path) != expected:
        raise ValueError("Unexpected parent file")
    raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    cfg = EncoderConfig(**raw["config"])
    if (cfg.width, cfg.layers, cfg.features) != (width, layers, features):
        raise ValueError("Unexpected encoder configuration")
    model = StreamingAffect(cfg)
    model.load_state_dict(raw["weights"], strict=True)
    return model.requires_grad_(False).eval()


def export(path, output, expected, width, layers, features):
    model = original(path, expected, width, layers, features)
    state = worker.core.state_digest(model.state_dict())
    cfg = asdict(model.cfg)
    total = sum(t.numel() for t in model.parameters())
    if not output.exists():
        with output.open("xb") as f:
            torch.save({"config": cfg, "weights": model.state_dict()}, f)
    del model
    record = {
        "export": digest(output),
        "state": state,
        "parameters": total,
        "config": cfg,
        "origin": expected,
    }
    worker.read_parent(output, record)
    return record


def shards(plan):
    rows = committed(predecessor.INPUTS)
    if (
        rows["windows"] != plan["source"]["windows"]
        or rows["plan"] != digest(predecessor.PLAN)
        or rows["code"] != predecessor.code_hashes()
    ):
        raise ValueError("Different pretraining source")
    worker.core.validate_index(plan, rows["shards"])
    return rows["shards"]


def signature(plan):
    return {
        "plan": digest(PLAN),
        "launcher": digest(Path(__file__)),
        "modules": {name: digest(path) for name, path in modules().items()},
        "predecessor": digest(predecessor.INPUTS),
        "shards": shards(plan),
    }


def seal_inputs():
    plan = design()
    lock = signature(plan)
    if lock["shards"] != predecessor.index_rows(plan):
        raise ValueError("Recomputed shard list differs from the frozen source")
    seed = plan["initialization"]
    ROOT.mkdir(parents=True, exist_ok=True)
    lock["parents"] = {
        name: export(
            parent_path(name),
            ROOT / (name + ".pt"),
            parent_digest(name),
            width,
            seed["depth"][-1],
            plan["design"]["channels"],
        )
        for name, width in zip(seed["parents"], seed["parent_widths"], strict=True)
    }
    write_once(INPUTS, lock)
    print(len(lock["shards"]), plan["source"]["windows"], digest(INPUTS), flush=True)


def sources():
    p = design()
    lock = committed(INPUTS)
    if {k: v for k, v in lock.items() if k != "parents"} != signature(p) or set(
        lock["parents"]
    ) != set(p["initialization"]["parents"]):
        raise ValueError("Changed training plan or modules")
    paths = {PLAN.name: PLAN, INPUTS.name: INPUTS, **modules()}
    for name, record in lock["parents"].items():
        pt = ROOT / (name + ".pt")
        if record["origin"] != parent_digest(name) or record["export"] != digest(pt):
            raise ValueError("Changed starting weights")
        paths[pt.name] = pt
    hashes = {key: digest(value) for key, value in paths.items()}
    for row in lock["shards"]:
        name = row["path"]
        paths[name] = Path(p["source"]["path"]) / name
        hashes[name] = row["sha256"]
    if set(paths) != allowlist(p) or any(not v.is_file() or v.is_symlink() for v in paths.values()):
        raise ValueError("Unsafe or incomplete request")
    return paths, hashes


def manifest(job, files, plan):
    if set(files) != allowlist(plan):
        raise ValueError("Unexpected upload")
    return {"job": job, "files": files, "gpu": "T4", "purpose": "causal_innovation"}


def command(folder, target, files, manifest, program=PROGRAM):
    cmd = remote.assemble(
        folder,
        target,
        "innovation",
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


def launch(preview):
    if not preview and LOCK.exists():
        raise ValueError("Fixed features already frozen")
    job = uuid.uuid4().hex
    files, hashes = sources()
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        dest = folder / "preview" if preview else ROOT / job
        cmd = command(folder, dest, files, manifest(job, hashes, design()))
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
