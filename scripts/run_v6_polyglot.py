import argparse
import json
import math
import re
import tempfile
import uuid
from pathlib import Path

from scripts import v6_study_job as remote
from scripts.v6_cache import digest
from scripts.v6_prosem import committed

ROOT = Path("out/encoder_v6/polyglot")
PLAN = Path("experiments/encoder_v6/polyglot_plan.json")
INPUTS = PLAN.with_name("polyglot_inputs.json")
FIT = PLAN.with_name("polyglot_adapters.json")
PROGRAM = "v6_polyglot_gpu.py"
ASSETS = {
    "plan.json": PLAN,
    PROGRAM: Path("scripts") / PROGRAM,
    "scripts/v6_chunk_gpu.py": Path("scripts/v6_chunk_gpu.py"),
    **{
        "adaptive_s2s/" + name + ".py": Path("src/adaptive_s2s") / (name + ".py")
        for name in ("chunk_teacher", "polyglot", "polyglot_mel")
    },
}
PINS = [Path("scripts") / (k + ".py") for k in ("run_v6_polyglot", "v6_study_job", "run_v6_colab")]
TIMEOUT = 4500


def design():
    committed(PLAN)
    cfg = json.loads(PLAN.read_bytes())
    train = cfg["training"]
    if (
        cfg["study"] != "polyglot_stream"
        or cfg["version"] != 1
        or (
            train["rows"],
            train["ticks"],
            train["batch"],
            train["epochs"],
            train["rank"],
            train["seed"],
        )
        != (5778, 194948, 16, 6, 8, 296103)
        or cfg["backbone"]["parameters"] != 88154112
    ):
        raise ValueError("Unsupported Whisper training design")
    return cfg


def request(proof, assets, job):
    parts = list(proof["files"])
    files = assets | proof["files"]
    if (
        not re.fullmatch("[a-f0-9]{32}", job)
        or not parts
        or parts != [f"mel_{i:03d}.npz" for i in range(len(parts))]
        or assets.keys() != ASSETS.keys()
        or (proof["rows"], proof["ticks"]) != (5778, 194948)
        or proof["width"] != 80
        or proof["precision"] != "float16"
        or any(not re.fullmatch("[a-f0-9]{64}", v) for v in files.values())
    ):
        raise ValueError("Unrecognized Whisper training bundle")
    return {
        "job": job,
        "shards": parts,
        "files": files,
        "rows": proof["rows"],
        "ticks": proof["ticks"],
    }


def bundle(job):
    cfg = design()
    committed(INPUTS)
    proof = json.loads(INPUTS.read_bytes())
    parent = PLAN.with_name("wf_inputs.json")
    if (
        cfg["pins"][parent.name] != committed(parent)
        or proof["split"] != json.loads(parent.read_bytes())["split"]
        or str(PLAN) not in proof["pins"]
        or "scripts/v6_polyglot_inputs.py" not in proof["pins"]
        or any(committed(Path(k)) != v for k, v in proof["pins"].items())
    ):
        raise ValueError("Unexpected feature provenance")
    spec = request(proof, {k: committed(v) for k, v in ASSETS.items()}, job)
    files = ASSETS | {name: ROOT / "train" / name for name in spec["shards"]}
    if any(v.is_symlink() or digest(v) != spec["files"][k] for k, v in files.items()):
        raise ValueError("Whisper inputs changed")
    lineage = {str(p): committed(p) for p in [*PINS, INPUTS]}
    return spec, files, lineage


def shapes(cfg):
    depth = cfg["backbone"]["layers"]
    w = cfg["backbone"]["width"]
    r = cfg["training"]["rank"]
    widths = {"self_attn." + prefix + "_proj": (w, w) for prefix in ("q", "k", "v", "out")}
    widths.update(fc1=(w, 4 * w), fc2=(4 * w, w))
    result = {}
    for i in range(depth):
        for name, (inputs, outputs) in widths.items():
            result[f"layers.{i}.{name}.down.weight"] = (r, inputs)
            result[f"layers.{i}.{name}.up.weight"] = (outputs, r)
    return result


def validate(item, job, folder, cfg):
    info = item.get("training")
    train = cfg["training"]
    epochs = train["epochs"]
    steps = math.ceil(train["rows"] / train["batch"]) * epochs
    if (
        not isinstance(info, dict)
        or set(info) != {"updates", "examples", "backoffs", "parameters", "loss"}
        or item["job"] != job
        or "T4" not in item["device"].split()
        or item["request"] != digest(folder / "request.json")
        or item["adapter"] != digest(folder / "adapter.pt")
        or item["replay"] != "all_taps_equal"
        or not 0 < item["seconds"] < TIMEOUT
        or not 0 < item["peak"] <= 16 * 2**30
        or info["parameters"] != sum(rows * cols for rows, cols in shapes(cfg).values())
        or info["updates"] != steps
        or info["examples"] != epochs * train["rows"]
        or type(info["backoffs"]) is not int
        or not 0 <= info["backoffs"] <= 4 * steps
        or len(info["loss"]) != epochs
        or not all(
            type(v) is float and -1e-5 <= v <= 2 * (1 + train["pool_weight"]) + 1e-5
            for v in info["loss"]
        )
    ):
        raise ValueError("Invalid Whisper T4 receipt")


def parameters(path, cfg):
    import torch

    values = torch.load(path, weights_only=True, map_location="cpu")
    spec = shapes(cfg)
    if values.keys() != spec.keys() or any(
        t.shape != spec[k]
        or t.dtype != torch.float32
        or not t.isfinite().all()
        or not t.count_nonzero()
        for k, t in values.items()
    ):
        raise ValueError("Invalid Whisper adapter")
    return values


def record(job):
    req, _, lineage = bundle(job)
    folder = ROOT / job
    if (
        folder.is_symlink()
        or {p.name for p in folder.iterdir()}
        != {"request.json", "lineage.json", "adapter.pt", "receipt.json"}
        or any(not p.is_file() or p.is_symlink() for p in folder.iterdir())
        or json.loads((folder / "request.json").read_bytes()) != req
        or json.loads((folder / "lineage.json").read_bytes()) != lineage
    ):
        raise ValueError("Incomplete or changed training bundle")
    info = json.loads((folder / "receipt.json").read_bytes())
    cfg = design()
    validate(info, job, folder, cfg)
    parameters(folder / "adapter.pt", cfg)
    return {"pins": lineage, "training": info}


def frozen():
    committed(FIT)
    stored = json.loads(FIT.read_bytes())
    job = stored["training"]["job"]
    if record(job) != stored:
        raise ValueError("Changed Whisper model or training source")
    return ROOT / job / "adapter.pt"


def launch(preview):
    if FIT.exists() and not preview:
        raise ValueError("Whisper training already locked")
    job = uuid.uuid4().hex
    req, files, lineage = bundle(job)
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        output = temp / "preview" if preview else ROOT / job
        cmd = remote.assemble(temp, output, "polyglot", PROGRAM, files, req, timeout=TIMEOUT)
        with (output / "lineage.json").open("x") as f:
            json.dump(lineage, f, indent=2)
        print(
            "polyglot",
            job,
            cmd.count("--upload"),
            sum(p.stat().st_size for p in files.values()),
            flush=True,
        )
        if not preview:
            remote.execute(cmd)
            info = json.loads((output / "receipt.json").read_bytes())
            validate(info, job, output, design())
            print("returned", job, info["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--preview", action="store_true")
    task.add_argument("--launch", action="store_true")
    task.add_argument("--freeze")
    task.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.freeze or args.verify:
        import torch

        from scripts.v6_nv_hold import write_once

        torch.set_num_threads(1)
        if args.freeze:
            result = record(args.freeze)
            write_once(FIT, result)
            print("Frozen", result["training"]["training"])
        else:
            print("Verified", digest(frozen()))
    else:
        launch(args.preview)
