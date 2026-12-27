import argparse
import json
import math
import re
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.affect_exits import DEPTHS, ExitReader, truncate
from scripts import run_v6_adaptation as adaptation
from scripts import run_v6_listener as growth
from scripts import v6_exits_gpu as gpu
from scripts import v6_study_job as remote
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

ROOT = growth.ROOT.with_name("exits")
PLAN = growth.EXP / "exits_plan.json"
SPEC = json.loads(PLAN.read_bytes())
PROGRAM = "v6_exits_gpu.py"
TRAIN = growth.SPEC["train"]
SOURCES = ("affect_exits.py", "affect_depth.py", "streaming_affect.py")


def lock(parent):
    if parent not in SPEC["studies"]:
        raise ValueError("Unknown width")
    return PLAN.with_name(f"exits_{parent}_dev.json")


def checked_plan():
    if committed(PLAN) != SPEC or committed(growth.PLAN) != growth.SPEC:
        raise ValueError("Modified training plan")
    if SPEC["seed_order"] != TRAIN["seeds"] or tuple(SPEC["depths"]) != DEPTHS:
        raise ValueError("Inconsistent training schedule")
    for name, sha in SPEC["pins"].items():
        if digest(Path(name)) != sha:
            raise ValueError(f"Modified input {name}")


@torch.inference_mode()
def check_slice(state, sample):
    model = gpu.listener.network(state).eval()
    reader = ExitReader(model)
    expected = reader(*sample)
    sizes = {}
    errors = {}
    for depth, pair in expected.items():
        prefix = gpu.listener.network(truncate(state, depth)).eval()
        sizes[str(depth)] = sum(p.numel() for p in prefix.parameters())
        result = torch.stack(prefix(*sample)[:2], 1)
        torch.testing.assert_close(result, pair, atol=2e-5, rtol=2e-5)
        errors[str(depth)] = float((result - pair).abs().max())
    return sizes, errors


def export(folder):
    source = Path("src/adaptive_s2s")
    files = {}
    for name in SOURCES:
        path = folder / name
        code = (
            (source / name)
            .read_text()
            .replace("from .streaming_affect import", "from streaming_affect import")
            .replace("from .affect_depth import", "from affect_depth import")
        )
        path.write_text(code)
        files[name] = path
    return files


def prepare(folder, job, parent):
    checked_plan()
    path, origin = adaptation.initial(parent)
    state = torch.load(path, map_location="cpu", weights_only=True)
    fields, counts = growth.examples()
    sample = gpu.listener.Examples(fields, "mixed", "cpu")
    sizes, errors = check_slice(state, sample.batch(sample.dev[:4]))
    packed = folder / "examples.npz"
    np.savez(packed, **fields)
    files = {
        PLAN.name: PLAN,
        growth.PLAN.name: growth.PLAN,
        PROGRAM: Path("scripts") / PROGRAM,
        "v6_listener_fit.py": Path("scripts/v6_listener_fit.py"),
        "v6_adaptation_gpu.py": Path("scripts/v6_adaptation_gpu.py"),
        packed.name: packed,
        parent + ".pt": path,
    } | export(folder)
    code = [
        Path(__file__),
        Path(growth.__file__),
        Path(adaptation.__file__),
        *(Path("src/adaptive_s2s") / name for name in SOURCES),
    ]
    return files, {
        "job": job,
        "parent": parent,
        "origin": origin,
        "config": state["config"],
        "counts": counts,
        "parameters": sizes,
        "max_abs": errors,
        "files": {k: digest(v) for k, v in files.items()},
        "code": {str(p): digest(p) for p in code},
    }


def launch(parent, preview):
    job = uuid.uuid4().hex
    if lock(parent).exists() and not preview:
        raise ValueError("Exit comparison already sealed")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        files, metadata = prepare(folder, job, parent)
        target = folder / "preview" if preview else ROOT / job
        cmd = remote.assemble(folder, target, "prefix", PROGRAM, files, metadata, timeout=16000)
        print(
            job,
            parent,
            cmd.count("--upload"),
            metadata["counts"],
            metadata["parameters"],
            metadata["max_abs"],
            flush=True,
        )
        if not preview:
            remote.execute(cmd)


def check_epochs(record, reference, count):
    grid = record["grid"]
    if len(grid) != count or len(reference) != count or any(len(r["depths"]) != 3 for r in grid):
        raise ValueError("Incomplete supervised exit grid")
    for k in range(len(DEPTHS)):
        values = [r["depths"][k] for r in grid]
        best = int(np.argmin([r["loss"] for r in values]))
        selected = record["selected"] if k == 2 else best
        growth.verify_selection(
            {"grid": values, "selected": selected}, [r[k] for r in reference], count
        )
    return record["selected"]


def verify_run(root, name, seed, data, trial, record):
    path = root / (name + ".pt")
    dev = root / (name + ".npy")
    if (
        record["weights"] != digest(path)
        or record["predictions"] != digest(dev)
        or record["steps"] != math.ceil(len(data.train) / TRAIN["batch_size"]) * TRAIN["epochs"]
        or record["permutations"] != gpu.listener.orders(data, TRAIN, seed)
        or len(record["masks"]) != TRAIN["epochs"]
        or record["parameters"] != trial["parameters"]["12"]
    ):
        raise ValueError("Mismatched fit or schedule")
    scores = np.load(dev, allow_pickle=False)
    reference = [gpu.calibrations(block, data, growth.SPEC) for block in scores]
    best = check_epochs(record, reference, TRAIN["epochs"] + 1)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["config"] != (trial["config"] | {"dropout": TRAIN["dropout"]}):
        raise ValueError("Changed encoder shape")
    reader = ExitReader(gpu.listener.network(state).eval())
    replay = gpu.development(reader, data, TRAIN["batch_size"])
    np.testing.assert_allclose(replay, scores[best], atol=0.002, rtol=0.0002)
    sizes, errors = check_slice(state, data.batch(data.dev[:6]))
    if sizes != trial["parameters"]:
        raise ValueError("Changed prefix size")
    print(name, best, round(reference[best][-1]["loss"], 6), flush=True)
    return record | {
        "replay_max_abs": float(np.abs(replay - scores[best]).max()),
        "slice_max_abs": errors,
    }, scores[0]


def names(parent):
    return [f"{parent}.{mode}.{seed}" for mode, seed in gpu.trials(SPEC)]


def freeze(parent, job):
    if not re.fullmatch("[a-f0-9]{32}", job):
        raise ValueError("Invalid job")
    root = ROOT / job
    request = root / "request.json"
    receipt = root / "receipt.json"
    trial = json.loads(request.read_bytes())
    result = json.loads(receipt.read_bytes())
    if (
        result["request"] != digest(request)
        or result["job"] != job
        or set(result["runs"]) != set(names(parent))
    ):
        raise ValueError("Wrong job or incomplete trial")
    with tempfile.TemporaryDirectory() as temp:
        _, rebuilt = prepare(Path(temp), job, parent)
    if trial != rebuilt:
        raise ValueError("Trial input drift")
    batch = gpu.listener.Examples(growth.examples()[0], "mixed", "cpu")
    checks = {}
    baseline = None
    masks = {}
    for (mode, seed), name in zip(gpu.trials(SPEC), names(parent), strict=True):
        rec = result["runs"][name]
        if masks.setdefault(seed, rec["masks"]) != rec["masks"]:
            raise ValueError("Time masks differ")
        checks[name], start = verify_run(root, name, seed, batch, trial, rec)
        if baseline is None:
            baseline = start
        np.testing.assert_allclose(start, baseline, atol=0.002, rtol=0.0002)
    write_once(lock(parent), result | {"inputs": trial, "receipt": digest(receipt), "runs": checks})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("parent", choices=SPEC["studies"])
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--preview", action="store_true")
    action.add_argument("--launch", action="store_true")
    action.add_argument("--freeze")
    args = cli.parse_args()
    if args.freeze:
        freeze(args.parent, args.freeze)
    else:
        launch(args.parent, args.preview)
