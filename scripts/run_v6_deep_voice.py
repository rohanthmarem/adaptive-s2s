import argparse
import json
import math
import re
import tempfile
import uuid
from pathlib import Path

import torch

from adaptive_s2s import gated_wave as wave
from scripts import v6_deep_voice_data as data
from scripts import v6_deep_voice_gpu as gpu
from scripts import v6_study_job as remote
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

PLAN = data.SPEC
FIT = PLAN.with_name("deep_voice_adapters.json")
ROOT = data.ROOT
PROGRAM = "v6_deep_voice_gpu.py"
ASSETS = {
    "plan.json": PLAN,
    PROGRAM: Path("scripts") / PROGRAM,
    "scripts/v6_chunk_gpu.py": Path("scripts/v6_chunk_gpu.py"),
    **{
        f"adaptive_s2s/{name}.py": Path(f"src/adaptive_s2s/{name}.py")
        for name in ("chunk_teacher", "gated_wave", "deep_voice")
    },
}
PINS = [
    Path("scripts/run_v6_deep_voice.py"),
    Path("scripts/v6_study_job.py"),
    Path("scripts/run_v6_colab.py"),
    data.SOURCE,
    data.INPUTS,
]


def design():
    plan = data.protocol()
    cfg = plan["training"]
    if (
        cfg["epochs"],
        cfg["seed"],
        cfg["batch"],
        cfg["loss"]["supervision"],
        cfg["loss"]["pair_weight"],
        cfg["exposure"]["updates"],
    ) != (6, 291229, 16, 0.2, 0.5, 2172):
        raise ValueError("Unrecognized training design")
    return plan


def valid_sha(v):
    return isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v) is not None


def request(proof, assets, job):
    names = list(proof["packs"])
    if (
        not re.fullmatch("[a-f0-9]{32}", job)
        or names != [f"features_{i:03}.npz" for i in range(48)]
        or set(assets) != gpu.ASSETS
        or proof["n"] != 5778
        or proof["frames"] != 779792
        or not all(map(valid_sha, (assets | proof["packs"]).values()))
    ):
        raise ValueError("Unapproved training request")
    return {
        "job": job,
        "n": proof["n"],
        "frames": proof["frames"],
        "files": assets | proof["packs"],
        "shards": names,
    }


def bundle(job):
    controls = committed(data.INPUTS)
    proof = committed(data.bank.INPUTS)
    if (
        controls["pins"]
        != {p.as_posix(): sha(p) for p in [PLAN, data.bank.INPUTS, data.prior.FIT, data.SOURCE]}
        or controls["cohort"]["n"] != proof["n"]
        or controls["frames"] != proof["frames"]
        or controls["epochs"] != 6
    ):
        raise ValueError("Inputs changed after schedule selection")
    assets = {key: sha(path) for key, path in ASSETS.items()} | {
        "orders.npz": controls["orders"],
        "prefix.pt": controls["prefix"],
    }
    req = request(proof, assets, job)
    req["launcher"] = {p.as_posix(): sha(p) for p in PINS}
    files = (
        ASSETS
        | {"orders.npz": data.ORDERS, "prefix.pt": data.prior.frozen()}
        | {name: data.bank.BASE / name for name in req["shards"]}
    )
    if req["files"] != {k: digest(v) for k, v in files.items()}:
        raise ValueError("Changed acoustic payload")
    return req, files


def schema():
    with torch.device("meta"):
        teacher = wave.GatedContext(gpu.GEOMETRY).requires_grad_(False)
        converted = wave.convert(teacher)
    return {
        k: p.shape
        for k, p in converted.named_parameters()
        if p.requires_grad and k.startswith("blocks.") and int(k.split(".")[1]) >= 16
    }


def check_adapter(path, record):
    expected = schema()
    values = torch.load(path, weights_only=True, map_location="cpu")
    if (
        {k: t.shape for k, t in values.items()} != expected
        or any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in values.values())
        or gpu.fingerprint(values) != record["final"]
    ):
        raise ValueError("Adapter mismatches training report")


def validate_runs(reports, plan):
    settings = plan["training"]
    epochs = settings["epochs"]
    if set(reports) != set(gpu.ARMS):
        raise ValueError("Missing training comparisons")
    for name, r in reports.items():
        if (
            r["parameters"] != 2396352
            or r["head"] != (0 if name == "aligned" else 20488)
            or r["updates"] != settings["exposure"]["updates"]
            or r["examples"] != epochs * plan["data"]["n"]
            or r["paired_groups"] != epochs * plan["data"]["pairs"]
            or not 0 <= r["backoffs"] <= 4 * r["updates"]
            or any(not valid_sha(r[k]) for k in ("initial", "final", "exposure"))
            or r["initial"] == r["final"]
            or any(len(r[k]) != epochs for k in ("loss", "matching", "supervised"))
        ):
            raise ValueError("Invalid training coverage")
        for total, base, labels in zip(r["loss"], r["matching"], r["supervised"], strict=True):
            if (
                not all(map(math.isfinite, (total, base, labels)))
                or not -1e-5 <= base <= 2.00001
                or labels < 0
                or (labels == 0) != (name == "aligned")
                or not math.isclose(
                    total,
                    base + settings["loss"]["supervision"] * labels,
                    rel_tol=1e-6,
                    abs_tol=1e-7,
                )
            ):
                raise ValueError("Incorrect training objective")
    if (
        any(len({r[k] for r in reports.values()}) != 1 for k in ("exposure", "initial"))
        or len({r["final"] for r in reports.values()}) != 3
        or reports["pair"]["head_initial"] != reports["acted"]["head_initial"]
        or not valid_sha(reports["pair"]["head_initial"])
    ):
        raise ValueError("Changed training control")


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
        check_adapter(path, result["training"][name])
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
            temp, target, "deepvoice", PROGRAM, files, req, timeout=cfg["training"]["timeout"]
        )
        print(
            "deepvoice",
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
