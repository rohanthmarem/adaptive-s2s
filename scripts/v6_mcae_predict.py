import argparse
import math
import time
from pathlib import Path

import numpy as np

from scripts import v6_mcae as data
from scripts import v6_subesco_predict as frozen
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

BANK = data.ROOT / "predictions"


def prediction_names():
    spec = data.SPEC
    if (
        set(frozen.CONTROLS) | {frozen.PRIOR.BASE} != set(spec["control"])
        or spec["seeds"] != frozen.exits.run.SPEC["seed_order"]
        or data.PUB["order"] != frozen.corpus.SPEC["emotions"]
    ):
        raise ValueError("Different calibration panels or labels")
    return [
        arm if seed is None else f"{arm}.{seed}"
        for arm in spec["models"]
        for seed in ([None] if arm in spec["control"] else spec["seeds"])
    ]


def dependencies(group):
    files = frozen.deps(group)
    files.pop(str(frozen.corpus.INPUTS))
    for p in [data.PLAN, data.INPUTS, Path(__file__), Path(data.__file__)]:
        files[str(p.relative_to(Path.cwd()) if p.is_absolute() else p)] = digest(p)
    return files


def jobs(group, files):
    for name, branches in frozen.families(group).items():
        yield name, branches, BANK / name, {"model": name, "outputs": branches, "files": files}


def capture(group, seconds):
    if (
        data.LOCK.exists()
        or data.AUDIT.exists()
        or group not in frozen.STUDIES
        or not math.isfinite(seconds)
        or seconds <= 0
    ):
        raise ValueError("Invalid stage or closed Mandarin archive")
    start = time.monotonic()
    _, blocks = data.manifest()
    root, runs = frozen.sources(group)
    files = dependencies(group)
    for name, branches, folder, stamp in jobs(group, files):
        model = None
        for i, block in enumerate(blocks, 1):
            path, key = frozen.destination(folder, stamp, block)
            if cached(path, key):
                continue
            if time.monotonic() - start >= seconds:
                print("partial", name, i - 1, flush=True)
                return
            if model is None:
                model = frozen.predict_one(name, group, root, runs)
            outputs = model(data.bank(block))
            save(path, key, frozen.pack(branches, outputs, block["n"]))
            if i % 20 == 0 or i == len(blocks):
                print(name, i, len(blocks), round(time.monotonic() - start, 1), flush=True)
        del model
    if files != dependencies(group):
        raise ValueError("Prediction code changed during capture")


def frozen_panel(rebuild):
    names, blocks = data.manifest()
    outputs = {}
    code = {}
    for group in frozen.STUDIES:
        code[group] = dependencies(group)
        if not rebuild:
            continue
        frozen.sources(group)
        for name, branches, folder, stamp in jobs(group, code[group]):
            joined = {}
            for block in blocks:
                path, key = frozen.destination(folder, stamp, block)
                if not cached(path, key):
                    raise ValueError(f"Incomplete or changed Mandarin predictions for {name}")
                with np.load(path, allow_pickle=False) as source:
                    arrays = dict(source)
                frozen.unpack(branches, arrays, block["n"])
                for k, v in arrays.items():
                    joined.setdefault(k, []).append(v)
            combined = {k: np.concatenate(v) for k, v in joined.items()}
            for branch, value in frozen.unpack(branches, combined, len(names)).items():
                if branch in outputs:
                    raise ValueError("Repeated Mandarin arm")
                target = BANK / (branch + ".npz")
                save(target, stamp, value)
                outputs[branch] = digest(target)
    return {"size": len(names), "inputs": digest(data.INPUTS), "code": code}, outputs


def validate(lock):
    expected = prediction_names()
    if len(set(expected)) != len(expected) or set(lock["models"]) != set(expected):
        raise ValueError("Unexpected Mandarin model panel")
    for name, sha in lock["models"].items():
        if digest(BANK / (name + ".npz")) != sha:
            raise ValueError("Modified Mandarin scores")
    return lock


def verified():
    lock = committed(data.LOCK)
    record, _ = frozen_panel(False)
    if lock != record | {"models": lock["models"]}:
        raise ValueError("Changed prediction dependency or cohort")
    return validate(lock)


def freeze():
    if data.LOCK.exists():
        return verified()
    record, models = frozen_panel(True)
    lock = validate(record | {"models": models})
    write_once(data.LOCK, lock)
    return lock


if __name__ == "__main__":
    import torch

    cli = argparse.ArgumentParser()
    cli.add_argument("group", choices=[*frozen.STUDIES, "freeze"])
    cli.add_argument("--seconds", type=float, default=900)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.group == "freeze":
        result = freeze()
        print(len(result["models"]), result["size"])
    else:
        capture(args.group, args.seconds)
