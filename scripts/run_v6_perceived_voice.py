import argparse
import json
import math
import re
import tempfile
import uuid
from pathlib import Path

import torch

from scripts import run_v6_deep_voice as prior
from scripts import v6_perceived_voice_data as data
from scripts import v6_perceived_voice_gpu as gpu
from scripts import v6_study_job as remote
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

PLAN = data.PLAN
FIT = PLAN.with_name("perceived_voice_adapters.json")
ROOT = data.ROOT
PROGRAM = gpu.PROGRAM
ASSETS = {
    "plan.json": PLAN,
    PROGRAM: Path("scripts") / PROGRAM,
    **{s: Path(s) for s in ("scripts/v6_chunk_gpu.py", "scripts/v6_deep_voice_gpu.py")},
    **{
        f"adaptive_s2s/{name}.py": Path(f"src/adaptive_s2s/{name}.py")
        for name in ("chunk_teacher", "gated_wave", "deep_voice", "perceived_voice")
    },
}


def design():
    plan = data.protocol()
    cfg = plan["training"]
    if (
        gpu.PLAN_SHA != data.PLAN_SHA
        or tuple(cfg["arms"]) != gpu.ARMS
        or cfg["loss"]["mix"] != gpu.MIX
        or (
            cfg["epochs"],
            cfg["seed"],
            cfg["batch"],
            cfg["loss"]["supervision"],
            cfg["exposure"]["updates"],
        )
        != (6, 101311, 16, 0.35, 2172)
    ):
        raise ValueError("Unrecognized voting design")
    return plan


def request(proof, assets, job):
    names = list(proof["packs"])
    if (
        not re.fullmatch("[a-f0-9]{32}", job)
        or names != [f"features_{i:03}.npz" for i in range(48)]
        or set(assets) != gpu.ASSETS
        or assets["plan.json"] != data.PLAN_SHA
        or proof["n"] != 5778
        or proof["frames"] != 779792
        or not all(map(prior.valid_sha, (assets | proof["packs"]).values()))
    ):
        raise ValueError("Unapproved perceptual training request")
    return {
        "job": job,
        "n": proof["n"],
        "frames": proof["frames"],
        "files": assets | proof["packs"],
        "shards": names,
    }


def bundle(job):
    data.build(True)
    inputs = committed(data.INPUTS)
    proof = committed(data.old.bank.INPUTS)
    if (
        inputs["pins"] != data.source_hashes()
        or inputs["plan"] != sha(PLAN)
        or inputs["cohort"]["n"] != proof["n"]
        or inputs["frames"] != proof["frames"]
        or inputs["epochs"] != 6
    ):
        raise ValueError("Perceptual inputs changed after verification")
    assets = {k: sha(v) for k, v in ASSETS.items()} | {
        "orders.npz": inputs["orders"],
        "prefix.pt": inputs["prefix"],
    }
    req = request(proof, assets, job)
    req["launcher"] = {
        str(p): sha(p)
        for p in (
            data.INPUTS,
            Path("scripts/run_v6_perceived_voice.py"),
            Path("scripts/v6_study_job.py"),
            Path("scripts/run_v6_colab.py"),
        )
    }
    files = (
        ASSETS
        | {"orders.npz": data.ORDERS, "prefix.pt": data.old.prior.frozen()}
        | {k: data.old.bank.BASE / k for k in req["shards"]}
    )
    if req["files"] != {k: digest(v) for k, v in files.items()}:
        raise ValueError("Acoustic input or training order changed")
    return req, files


def validate_runs(reports, plan):
    cfg = plan["training"]
    epochs = cfg["epochs"]
    counts = {
        "parameters": 2396352,
        "head": 40976,
        "updates": cfg["exposure"]["updates"],
        "examples": epochs * plan["data"]["n"],
        "paired_groups": epochs * plan["data"]["pairs"],
    }
    if set(reports) != set(gpu.ARMS):
        raise ValueError("All four arms required")
    for r in reports.values():
        if (
            any(type(r[k]) is not int or r[k] != v for k, v in counts.items())
            or type(r["backoffs"]) is not int
            or not 0 <= r["backoffs"] <= 4 * r["updates"]
            or any(
                not prior.valid_sha(r[k])
                for k in ("initial", "head_initial", "final", "exposure")
            )
            or r["initial"] == r["final"]
            or any(len(r[k]) != epochs for k in ("loss", "matching", "supervised"))
        ):
            raise ValueError("Incomplete perceptual training")
        for total, base, labels in zip(
            r["loss"], r["matching"], r["supervised"], strict=True
        ):
            if (
                not all(map(math.isfinite, (total, base, labels)))
                or not -1e-5 <= base <= 2.00001
                or labels <= 0
                or not math.isclose(
                    total,
                    base + cfg["loss"]["supervision"] * labels,
                    rel_tol=1e-6,
                    abs_tol=1e-7,
                )
            ):
                raise ValueError("Incorrect perceptual objective")
    if any(
        len({r[k] for r in reports.values()}) != 1
        for k in ("initial", "head_initial", "exposure")
    ) or len({r["final"] for r in reports.values()}) != len(gpu.ARMS):
        raise ValueError("Non-matched training or collapsed updates")


def record(job):
    plan = design()
    req, _ = bundle(job)
    folder = ROOT / job
    request_file = folder / "request.json"
    if req != json.loads(request_file.read_bytes()):
        raise ValueError("Unverified training request")
    result = json.loads((folder / "receipt.json").read_bytes())
    if (
        result["job"] != job
        or "T4" not in result["device"].split()
        or result["request"] != digest(request_file)
        or not 0 < result["seconds"] < plan["training"]["timeout"]
        or not 0 < result["peak"] <= 16 * 2**30
        or set(result["reproduced"]) != set(gpu.ARMS)
    ):
        raise ValueError("Invalid GPU receipt")
    validate_runs(result["training"], plan)
    for name, r in result["reproduced"].items():
        path = folder / f"{name}.pt"
        if r != {"sha": digest(path), "replay": "all_taps_equal"}:
            raise ValueError("Unverified saved parameters")
        prior.check_adapter(path, result["training"][name])
    return {"inputs": sha(data.INPUTS), "plan": sha(PLAN), "training": result}


def frozen():
    stored = committed(FIT)
    job = stored["training"]["job"]
    if record(job) != stored:
        raise ValueError("Changed acoustic adaptation")
    return ROOT / job


def launch(preview):
    if FIT.exists() and not preview:
        raise ValueError("Completed training already sealed")
    cfg = design()
    job = uuid.uuid4().hex
    req, files = bundle(job)
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        target = temp / "preview" if preview else ROOT / job
        cmd = remote.assemble(
            temp,
            target,
            "perceivedvoice",
            PROGRAM,
            files,
            req,
            timeout=cfg["training"]["timeout"],
        )
        print(
            "perceivedvoice",
            job,
            cmd.count("--upload"),
            sum(f.stat().st_size for f in files.values()),
            flush=True,
        )
        if not preview:
            remote.execute(cmd)
            print("returned", record(job)["training"]["seconds"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser()
    task = cli.add_mutually_exclusive_group(required=True)
    task.add_argument("--preview", action="store_true")
    task.add_argument("--launch", action="store_true")
    task.add_argument("--freeze")
    task.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.freeze:
        result = record(args.freeze)
        write_once(FIT, result)
        print(result["training"]["training"])
    elif args.verify:
        print(frozen(), digest(FIT))
    else:
        launch(args.preview)
