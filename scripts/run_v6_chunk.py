import argparse
import io
import json
import math
import re
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch

from scripts import v6_study_job as remote
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed

PLAN = Path("experiments/encoder_v6/chunk_teacher_plan.json")
INPUTS = PLAN.with_name("chunk_inputs.json")
CHECK = PLAN.with_name("chunk_parity.json")
FIT = PLAN.with_name("chunk_fit.json")
ROOT = Path("out/encoder_v6/chunk")
META = Path("out/causal_prosody_v4/cache/affect_meta.json")
PROGRAM = "v6_chunk_gpu.py"
ASSETS = {
    "plan.json": PLAN,
    PROGRAM: Path("scripts") / PROGRAM,
    "adaptive_s2s/chunk_teacher.py": Path("src/adaptive_s2s/chunk_teacher.py"),
}
PINS = [
    Path("scripts/run_v6_chunk.py"),
    Path("scripts/v6_study_job.py"),
    Path("scripts/run_v6_colab.py"),
]


def design():
    committed(PLAN)
    cfg = json.loads(PLAN.read_bytes())
    if (
        cfg["version"] != 1
        or cfg["data"]["training_folds"] != [0, 1, 2, 3]
        or cfg["data"]["validation_folds"] != [4]
        or cfg["data"]["test_folds"] != [-1]
        or cfg["adapt"]["batch"] != 20
        or cfg["adapt"]["epochs"] != 8
        or cfg["adapt"]["seed"] != 51283
    ):
        raise ValueError("Unknown training plan")
    return cfg


def selection(rows, index, features, encoder):
    assignments = {}
    ids = set()
    recordings = []
    offsets = []
    start = 0
    for row in rows:
        actor = row["corpus"], row["speaker"]
        fold = row["fold"]
        if (
            actor[0] not in ("cremad", "ravdess")
            or not actor[1]
            or row["id"] in ids
            or type(fold) is not int
            or not -1 <= fold <= 4
            or assignments.setdefault(actor, fold) != fold
        ):
            raise ValueError("Unexpected or overlapping speaker split")
        ids.add(row["id"])
        if fold < 0:
            continue
        recordings.append(row["id"])
        size = row["n_ticks"]
        if type(size) is not int or not 1 <= size <= 64:
            raise ValueError("Unverified number of frames")
        end = start + 4 * size
        if fold < 4:
            offsets.append((start, end))
        start = end
    if (
        index["encoder"] != encoder
        or index["processed"] != len(recordings)
        or index["ids"] != recordings
        or features.shape != (start, 512)
        or features.dtype != np.float16
        or not offsets
    ):
        raise ValueError("Ordered convolution bank and split disagree")
    return offsets


def write_pack(path, frames, spans, limit):
    lengths = np.array([end - start for start, end in spans], dtype=np.int64)
    bank = np.concatenate([frames[start:end] for start, end in spans])
    if not np.isfinite(bank).all():
        raise ValueError("Nonfinite training frames")
    buf = io.BytesIO()
    np.savez(buf, frames=bank, lengths=lengths)
    data = buf.getbuffer()
    if len(data) > limit:
        raise ValueError("Feature segment over upload budget")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Cached training frames differ")
    else:
        with path.open("xb") as stream:
            stream.write(data)
    return digest(path)


def export(frames, offsets, stage, limit):
    stage.mkdir(parents=True, exist_ok=True)
    first = 0
    size = 0
    packs = {}
    for i, (start, end) in enumerate(offsets):
        row_bytes = (end - start) * 1024 + 8
        if i > first and size + row_bytes + 1024 > limit:
            name = f"features_{len(packs):03}.npz"
            packs[name] = write_pack(stage / name, frames, offsets[first:i], limit)
            first = i
            size = 0
        size += row_bytes
    name = f"features_{len(packs):03}.npz"
    packs[name] = write_pack(stage / name, frames, offsets[first:], limit)
    return packs


def sources():
    return (
        {name: committed(path) for name, path in ASSETS.items()},
        {p.as_posix(): committed(p) for p in PINS},
    )


def prepare():
    cfg = design()
    upload, pins = sources()
    data = cfg["data"]
    source = Path(data["source"])
    manifest = Path(data["manifest"])
    index = json.loads(manifest.read_bytes())
    rows = json.loads(META.read_bytes())
    frames = np.load(source, allow_pickle=False, mmap_mode="r")
    offsets = selection(rows, index, frames, cfg["base"]["sha"])
    count = sum(b - a for a, b in offsets)
    if len(offsets) != 5778 or count != 779792 or index["processed"] != 7106 or len(rows) != 8882:
        raise ValueError("Partial public training bank")
    packs = export(frames, offsets, ROOT / "features", data["max_part_mib"] * 2**20)
    proof = {
        "n": len(offsets),
        "frames": count,
        "source": digest(source),
        "split": digest(META),
        "manifest": digest(manifest),
        "assets": upload,
        "pins": pins,
        "packs": packs,
    }
    write_once(INPUTS, proof)
    print(len(offsets), count, len(packs), digest(INPUTS), flush=True)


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
    if sources() != (proof["assets"], proof["pins"]):
        raise ValueError("Changed experiment sources")
    req = request(proof, proof["assets"], job)
    files = ASSETS | {name: ROOT / "features" / name for name in req["shards"]}
    return req, files


def validate(check, job, folder, cfg):
    fit = check["training"]
    n = 5778
    a = cfg["adapt"]
    if (
        check["job"] != job
        or "T4" not in check["device"].split()
        or check["request"] != digest(folder / "request.json")
        or check["adapter"] != digest(folder / "adapter.pt")
        or check["replay"] != "all_taps_equal"
        or not 0 < check["seconds"] < a["timeout"]
        or not 0 < check["peak"] <= 16 * 2**30
        or fit["parameters"] != 4253452
        or fit["updates"] != a["epochs"] * math.ceil(n / a["batch"])
        or fit["examples"] != n * a["epochs"]
        or len(fit["loss"]) != a["epochs"]
        or not all(-1e-5 <= loss <= 2.00001 for loss in fit["loss"])
    ):
        raise ValueError("Invalid acoustic training receipt")
    values = torch.load(folder / "adapter.pt", weights_only=True, map_location="cpu")
    if sum(p.numel() for p in values.values()) != fit["parameters"] or any(
        p.dtype != torch.float32 or not p.isfinite().all() for p in values.values()
    ):
        raise ValueError("Invalid adapter payload")


def record(job):
    req, _ = bundle(job)
    folder = ROOT / job
    if req != json.loads((folder / "request.json").read_bytes()):
        raise ValueError("Unverified training request")
    receipt = json.loads((folder / "receipt.json").read_bytes())
    validate(receipt, job, folder, design())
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
    if not preview:
        committed(CHECK)
        check = json.loads(CHECK.read_bytes())
        if check["inputs"] != committed(INPUTS) or check["passed"] is not True:
            raise ValueError("Streaming parity prerequisite failed")
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        target = temp / "preview" if preview else ROOT / job
        cmd = remote.assemble(
            temp, target, "chunk", PROGRAM, files, req, timeout=cfg["adapt"]["timeout"]
        )
        print(
            "chunk",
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
    task.add_argument("--prepare", action="store_true")
    task.add_argument("--preview", action="store_true")
    task.add_argument("--launch", action="store_true")
    task.add_argument("--freeze")
    task.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.prepare:
        prepare()
    elif args.freeze:
        result = record(args.freeze)
        write_once(FIT, result)
        print(result["training"]["training"])
    elif args.verify:
        print(digest(frozen()))
    else:
        launch(args.preview)
