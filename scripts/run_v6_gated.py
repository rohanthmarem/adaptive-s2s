import argparse
import json
import math
import re
import tempfile
import uuid
from pathlib import Path

import torch

from adaptive_s2s import gated_wave as wave
from scripts import v6_gated_features as bank
from scripts import v6_study_job as remote
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed

PLAN = bank.proof.SPEC
INPUTS = bank.INPUTS
ROOT = bank.proof.ROOT
CHECK = bank.proof.PARITY
FIT = PLAN.with_name("wf_adapters.json")
PROGRAM = "v6_gated_gpu.py"
ASSETS = {
    "plan.json": PLAN,
    PROGRAM: Path("scripts") / PROGRAM,
    "scripts/v6_chunk_gpu.py": Path("scripts/v6_chunk_gpu.py"),
    "adaptive_s2s/gated_wave.py": Path("src/adaptive_s2s/gated_wave.py"),
    "adaptive_s2s/chunk_teacher.py": Path("src/adaptive_s2s/chunk_teacher.py"),
}
PINS = [
    Path("scripts/run_v6_gated.py"),
    Path("scripts/v6_study_job.py"),
    Path("scripts/run_v6_colab.py"),
]


def design():
    plan = bank.guard()
    cfg = plan["training"]
    if (cfg["batch"], cfg["epochs"], cfg["position_epochs"], cfg["seed"]) != (16, 8, 1, 62713):
        raise ValueError("Unknown WavLM adaptation plan")
    return plan


def request(proof, assets, job):
    names = list(proof["packs"])
    if (
        not re.fullmatch("[a-f0-9]{32}", job)
        or not names
        or names != [f"features_{i:03}.npz" for i in range(len(names))]
        or assets.keys() != ASSETS.keys()
        or proof["n"] != 5778
        or proof["frames"] != 779792
        or any(not re.fullmatch("[a-f0-9]{64}", v) for v in (assets | proof["packs"]).values())
    ):
        raise ValueError("Unexpected upload layout")
    return {
        "job": job,
        "shards": names,
        "n": proof["n"],
        "frames": proof["frames"],
        "files": assets | proof["packs"],
    }


def bundle(job):
    committed(INPUTS)
    proof = json.loads(INPUTS.read_bytes())
    if (
        proof["pins"] != {p.as_posix(): committed(p) for p in bank.SOURCES}
        or proof["split"] != digest(bank.META)
        or proof["dtype"] != "float16"
        or proof["width"] != 512
    ):
        raise ValueError("Changed convolution extraction")
    req = request(proof, {k: committed(v) for k, v in ASSETS.items()}, job)
    req["launcher"] = {k.as_posix(): committed(k) for k in PINS}
    files = ASSETS | {name: bank.BASE / name for name in req["shards"]}
    if req["files"] != {k: digest(v) for k, v in files.items()}:
        raise ValueError("Modified training features")
    return req, files


def validate(check, job, folder, cfg):
    fit = check["training"]
    settings = cfg["training"]
    n = cfg["data"]["n"]
    if (
        check["job"] != job
        or "T4" not in check["device"].split()
        or check["request"] != digest(folder / "request.json")
        or check["adapter"] != digest(folder / "adapter.pt")
        or check["replay"] != "all_taps_equal"
        or not 0 < check["seconds"] < settings["timeout"]
        or not 0 < check["peak"] <= 16 * 2**30
        or fit["parameters"] != 9059712
    ):
        raise ValueError("Invalid WavLM training receipt")
    for tag, count in (("position", "position_epochs"), ("full", "epochs")):
        phase = fit[tag]
        epochs = settings[count]
        if (
            phase["updates"] != epochs * math.ceil(n / settings["batch"])
            or phase["examples"] != n * epochs
            or len(phase["loss"]) != epochs
            or not 0 <= phase["backoffs"] <= 4 * phase["updates"]
            or not all(
                math.isfinite(v) and v >= -1e-5 and (tag == "position" or v <= 2.00001)
                for v in phase["loss"]
            )
        ):
            raise ValueError("Invalid WavLM phase")
    values = torch.load(folder / "adapter.pt", weights_only=True, map_location="cpu")
    if sum(p.numel() for p in values.values()) != fit["parameters"] or any(
        p.dtype != torch.float32 or not p.isfinite().all() for p in values.values()
    ):
        raise ValueError("Invalid adapter payload")


def check_keys(path):
    with torch.device("meta"):
        reference = wave.GatedContext(wave.Geometry()).requires_grad_(False)
        model = wave.convert(reference)
    expected = {k: t.shape for k, t in model.named_parameters() if t.requires_grad}
    values = torch.load(path, weights_only=True, map_location="meta")
    if {k: t.shape for k, t in values.items()} != expected:
        raise ValueError("Incorrect adaptation keys or dimensions")


def record(job):
    req, _ = bundle(job)
    folder = ROOT / job
    if req != json.loads((folder / "request.json").read_bytes()):
        raise ValueError("Unverified training request")
    receipt = json.loads((folder / "receipt.json").read_bytes())
    validate(receipt, job, folder, design())
    check_keys(folder / "adapter.pt")
    return {"inputs": committed(INPUTS), "parity": committed(CHECK), "training": receipt}


def frozen():
    committed(FIT)
    stored = json.loads(FIT.read_bytes())
    job = stored["training"]["job"]
    if record(job) != stored:
        raise ValueError("Changed adaptation")
    return ROOT / job / "adapter.pt"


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
            temp, target, "gatedwave", PROGRAM, files, req, timeout=cfg["training"]["timeout"]
        )
        print(
            "gatedwave",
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
        print(digest(frozen()))
    else:
        launch(args.preview)
