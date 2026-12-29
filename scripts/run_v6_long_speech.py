from __future__ import annotations

import argparse
import json
import re
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch

from scripts import run_v6_deep_voice as deep
from scripts import v6_long_speech_data as data
from scripts import v6_long_speech_gpu as gpu
from scripts import v6_study_job as remote
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

ROOT = data.ROOT / "remote"
LAUNCHER = Path("scripts/run_v6_long_speech.py")
PINS = [
    LAUNCHER,
    Path("scripts/v6_study_job.py"),
    Path("scripts/run_v6_colab.py"),
    data.HERE,
    data.INPUTS,
    deep.FIT,
    deep.data.prior.FIT,
]


def folder(job):
    if not isinstance(job, str) or not re.fullmatch("[a-f0-9]{32}", job):
        raise ValueError("Invalid GPU trial")
    return ROOT / job


def assets():
    earlier = deep.data.prior
    names = {
        "base.json": deep.PLAN,
        "plan.json": data.DESIGN,
        gpu.PROGRAM: Path("scripts") / gpu.PROGRAM,
        "LICENSE": data.LICENSE,
        "prefix.pt": earlier.ROOT / committed(earlier.FIT)["training"]["job"] / "adapter.pt",
        "pair.pt": deep.ROOT / committed(deep.FIT)["training"]["job"] / "pair.pt",
    }
    for key in gpu.ASSETS - names.keys():
        if not key.endswith(".py"):
            raise ValueError("Unexpected asset type")
        names[key] = Path("src") / key if key.startswith("adaptive_s2s/") else Path(key)
    return names


def bundle(job):
    folder(job)
    data.protocol()
    record = committed(data.INPUTS)
    if record != data.capture(False):
        raise ValueError("Unverified input panels")
    upload = assets()
    expected = {k: sha(path) for k, path in upload.items() if path.suffix in {".json", ".py"}}
    earlier = deep.data.prior
    if upload["prefix.pt"] != earlier.frozen() or upload["pair.pt"] != deep.frozen() / "pair.pt":
        raise ValueError("Unvalidated encoders")
    expected["prefix.pt"] = digest(upload["prefix.pt"])
    expected["pair.pt"] = digest(upload["pair.pt"])
    expected["LICENSE"] = record["license"]
    hashes = expected | record["packs"]
    files = upload | {key: data.ROOT / "inputs" / key for key in gpu.PACKS}
    if (
        set(files) != gpu.ASSETS | set(gpu.PACKS)
        or record["n"] != data.SIZE
        or record["source"] != deep.design()["base"]["sha"]
        or set(record["packs"]) != set(gpu.PACKS)
        or len(record["samples"]) != data.SIZE
        or record["ticks"] != sum((k + 1279) // 1280 for k in record["samples"])
        or any(
            p.is_symlink() or not p.is_file() or digest(p) != hashes[k] for k, p in files.items()
        )
        or sum(p.stat().st_size for p in files.values()) > 570 * 2**20
    ):
        raise ValueError("Unexpected long speech job payload")
    req = {
        "job": job,
        "files": hashes,
        "n": record["n"],
        "ticks": record["ticks"],
        "samples": record["samples"],
        "order": record["order"],
        "launcher": {p.as_posix(): sha(p) for p in PINS},
    }
    return req, files


def validate(result, job, request, ticks):
    if (
        set(result)
        != {
            "job",
            "request",
            "n",
            "ticks",
            "device",
            "witness",
            "full_repeat",
            "outputs",
            "torch",
            "numpy",
            "seconds",
            "peak",
            "setup",
        }
        or result["job"] != job
        or result["request"] != request
        or result["n"] != data.SIZE
        or result["ticks"] != ticks
        or result["device"] not in ("Tesla T4", "NVIDIA T4", "T4")
        or result["witness"] != gpu.WITNESSES
        or result["full_repeat"] != [0.0] * len(gpu.WITNESSES)
        or set(result["outputs"]) != {"hidden.npz", "witness.npz"}
        or any(not deep.valid_sha(x) for x in result["outputs"].values())
        or not all(isinstance(result[k], str) and result[k] for k in ("torch", "numpy"))
        or not 0 < result["setup"] < result["seconds"] < data.PLAN["execution"]["timeout"]
        or not 0 < result["peak"] <= 16 * 2**30
    ):
        raise ValueError("Invalid remote evidence")


def load(path, expected):
    if path.is_symlink() or not path.is_file() or digest(path) != expected:
        raise ValueError("Unverified pooled frames")
    with np.load(path, allow_pickle=False) as store:
        if len(store.files) != len(gpu.NAMES) or set(store.files) != set(gpu.NAMES):
            raise ValueError("Wrong layer inventory")
        return {k: store[k] for k in gpu.NAMES}


def confirm(nets, witness, samples):
    observed = []
    for index in gpu.WITNESSES:
        pack, within = divmod(index, data.GROUP)
        start = pack * data.GROUP
        frames = gpu.unpack(
            data.ROOT / "inputs" / gpu.PACKS[pack], samples[start : start + data.GROUP]
        )[within]
        if len(frames) < gpu.TICKS * 4:
            raise ValueError("Short witness")
        observed.append(gpu.encode(nets, frames[: gpu.TICKS * 4], "cpu"))
    return gpu.compare(gpu.stacked(observed), witness, data.PLAN["execution"]["cpu_replay_atol"])


def files_for(job, record):
    root = folder(job)
    arrays, witness = [
        load(root / file, record["outputs"][file]) for file in ("hidden.npz", "witness.npz")
    ]
    gpu.validate(arrays, witness)
    return arrays, witness


def record(job):
    root = folder(job)
    req, paths = bundle(job)
    source = root / "request.json"
    resultfile = root / "receipt.json"
    if (
        root.is_symlink()
        or source.is_symlink()
        or resultfile.is_symlink()
        or json.loads(source.read_bytes()) != req
    ):
        raise ValueError("Unverified request")
    result = json.loads(resultfile.read_bytes())
    validate(result, job, digest(source), req["ticks"])
    _, witness = files_for(job, result)
    prefix, update = [
        torch.load(paths[k], weights_only=True, map_location="cpu")
        for k in ("prefix.pt", "pair.pt")
    ]
    nets = gpu.models(data.bank.proof.pretrained(), prefix, update, "cpu")
    gap = confirm(nets, witness, req["samples"])
    return {
        "remote": result,
        "request": digest(source),
        "inputs": sha(data.INPUTS),
        "plan": sha(data.DESIGN),
        "order": req["order"],
        "cpu_prefix_max_abs": gap,
        "cpu_ticks": gpu.TICKS,
        "receipt": digest(resultfile),
    }


def sealed():
    stored = committed(data.HIDDEN)
    if record(stored["remote"]["job"]) != stored:
        raise ValueError("Unknown frozen remote")
    return stored


def launch(preview):
    if data.HIDDEN.exists() and not preview:
        raise FileExistsError("Returned panel already frozen")
    job = uuid.uuid4().hex
    req, files = bundle(job)
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        target = temp / "preview" if preview else folder(job)
        cmd = remote.assemble(
            temp,
            target,
            "longspeech",
            gpu.PROGRAM,
            files,
            req,
            timeout=data.PLAN["execution"]["timeout"],
        )
        print(
            "longspeech",
            job,
            cmd.count("--upload"),
            sum(p.stat().st_size for p in files.values()),
            flush=True,
        )
        if not preview:
            remote.execute(cmd)
            result = json.loads((target / "receipt.json").read_bytes())
            validate(result, job, digest(target / "request.json"), req["ticks"])
            print("returned", job, result["seconds"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--launch", action="store_true")
    mode.add_argument("--freeze")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        evidence = record(args.freeze)
        write_once(data.HIDDEN, evidence)
        print("sealed", evidence["remote"]["n"], evidence["cpu_prefix_max_abs"])
    elif args.verify:
        print("verified", sealed()["cpu_prefix_max_abs"])
    else:
        launch(args.preview)
