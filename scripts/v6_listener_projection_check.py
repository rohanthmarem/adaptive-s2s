import argparse
import json

import numpy as np
import torch

from scripts import v6_listener_frames as frames
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

POLICY = frames.SPEC.with_name("listener_projection_recovery.json")


def equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


def compare(name, source, ticks, train, target, saved):
    basis = frames.fit_basis(source, ticks, train, 64)
    fields = frames.fields(name, basis)
    if any(k not in saved or not equal(saved[k], v) for k, v in fields.items()):
        raise ValueError("Training basis failed to replay")
    if not equal(target, frames.project(source, basis)):
        raise ValueError("Stored frames differ from the training projection")


def record(meta, traces, path, sha, ticks):
    if (
        meta["split"] != frames.DEV
        or set(traces) != {"pair", "wave"}
        or not traces["pair"]
        or not traces["wave"]
    ):
        raise ValueError("Expected complete development sources")
    return meta | {
        "frames": traces,
        "basis": digest(path),
        "output": sha,
        "rows": len(ticks),
        "total": int(ticks.sum()),
    }


def validate(meta, raw):
    ticks = frames.bank.valid_ticks(raw["ticks"])
    partition = frames.ROOT / frames.DEV
    path = frames.projection_path()
    block = json.loads(path.with_suffix(".json").read_bytes())["inputs"]
    origin = meta | {"frames": block["frames"]}
    bases = frames.bank.block(path, origin, False)
    if set(bases) != {
        f"{name}_{key}" for name in frames.NAMES for key in frames.sv.Projection._fields
    }:
        raise ValueError("Unexpected training basis")
    path_sha = digest(path)
    out = partition / "data.npz"
    saved = frames.bank.block(out, origin | {"basis": path_sha}, False)
    data_sha = digest(out)
    if (
        set(saved) != {"states", "ticks"}
        or not equal(saved["ticks"], raw["ticks"])
        or saved["states"].shape != (int(ticks.sum()), 192)
    ):
        raise ValueError("Incomplete turn lengths or frame matrix")
    parts = np.split(saved["states"], 3, axis=1)
    joined, joint_hash = frames.pair(frames.DEV, meta, ticks, False)
    for i, name in enumerate(frames.NAMES[:2]):
        compare(name, joined[:, 320 * i : 320 * (i + 1)], ticks, raw["train"], parts[i], bases)
    del joined
    acoustic, files = frames.wave(frames.DEV, meta, ticks, False, None)
    compare(frames.NAMES[2], acoustic, ticks, raw["train"], parts[2], bases)
    del acoustic
    traces = {"pair": joint_hash, "wave": files}
    result = record(meta, traces, path, data_sha, ticks)
    if (
        traces != origin["frames"]
        or path_sha != result["basis"]
        or data_sha != digest(out)
        or frames.identity(frames.DEV) != meta
    ):
        raise ValueError("Development sources or cached projection changed")
    return result


def main(verify):
    frames.require(frames.DEV, not verify)
    settings = committed(POLICY)
    if (
        settings["phase"] != "frame_projection_development_only"
        or settings["plan"] != str(frames.SPEC.relative_to(frames.SPEC.parents[2]))
        or settings["admission_mib"] != 3545
    ):
        raise ValueError("Invalid development recovery")
    result = validate(frames.identity(frames.DEV), frames.raw_panel(frames.DEV))
    if verify:
        if result != frames.details(frames.DEV)[2] or result != committed(frames.INPUTS):
            raise ValueError("Different feature inventory after controlled replay")
    else:
        write_once(frames.INPUTS, result)
    print(
        "verified", result["rows"], result["total"], result["basis"], result["output"], flush=True
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    main(cli.parse_args().verify)
