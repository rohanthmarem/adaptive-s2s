import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts import v6_innovation_bank as bank
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

SCHEDULE = bank.job.PLAN.with_name("innovation_teacher_schedule.json")
PROOF = SCHEDULE.with_name("innovation_teacher_parts.json")
SPEC = json.loads(SCHEDULE.read_bytes())
DIRECTORY = bank.STORAGE / "teacher_parts"


def partitions(sizes):
    groups = SPEC["process_groups"]
    if (
        len(sizes) != SPEC["n"]
        or sum(groups) != len(sizes)
        or any(n % 128 for n in groups[:-1])
        or min(groups) < 1
    ):
        raise ValueError("Unexpected cohort or changed teacher batch boundaries")
    return np.split(np.argsort(sizes, kind="stable"), np.cumsum(groups)[:-1])


def merge(parts, values, width):
    order = np.concatenate(parts)
    if not np.array_equal(np.sort(order), np.arange(len(order))):
        raise ValueError("Incomplete teacher row coverage")
    output = np.empty((len(order), width), dtype=np.float64)
    frames = 0
    for indices, part in zip(parts, values, strict=True):
        matrix = part["pooled"]
        count = part["frames"]
        if (
            not np.array_equal(part["ids"], indices)
            or matrix.shape != (len(indices), width)
            or matrix.dtype != np.float64
            or not np.isfinite(matrix).all()
            or count.shape != ()
            or count.dtype.kind not in "iu"
            or count <= 0
        ):
            raise ValueError("Invalid teacher feature block")
        output[indices] = matrix
        frames += int(count)
    return {"pooled": output, "frames": np.array(frames)}


def path(i):
    return DIRECTORY / f"{int(i):02d}.npz"


def read(i, meta):
    if path(i).is_symlink() or not cached(path(i), meta | {"part": i}):
        raise ValueError("Missing or changed teacher feature block")
    with np.load(path(i), allow_pickle=False) as f:
        return dict(f)


def run(which):
    if committed(SCHEDULE) != SPEC or digest(Path(bank.__file__)) != SPEC["bank_sha256"]:
        raise ValueError("Changed Polish teacher operator")
    bank.seal.sealed()
    committed(bank.panel.RULES)
    waves = bank.panel.read()
    sizes = [len(w) for w in waves]
    parts = partitions(sizes)
    base = bank.signature(bank.TEACHER)
    meta = {"operator": base, "schedule": digest(SCHEDULE), "slicer": digest(Path(__file__))}
    if which not in ("join", "verify"):
        i = int(which)
        if not 0 <= i < len(parts) or path(i).exists() or path(i).with_suffix(".json").exists():
            raise ValueError("Invalid or already populated teacher partition")
        ids = parts[i]
        selection = [waves[j] for j in ids]
        del waves
        with torch.inference_mode():
            block = bank.teacher(selection, bank.language.model_fn(bank.TEACHER))
        save(path(i), meta | {"part": i}, block | {"ids": ids})
        print(i, len(ids), int(read(i, meta)["frames"]), digest(path(i)))
        return
    del waves
    result = merge(parts, (read(i, meta) for i in range(len(parts))), 1536)
    if result["frames"] != sum(1 + (n - 400) // 320 for n in sizes):
        raise ValueError("Different frame count")
    dst = bank.path(bank.TEACHER)
    if which == "join" and not dst.exists():
        save(dst, base, result)
    with np.load(bank.verified(bank.TEACHER), allow_pickle=False) as stored:
        if set(stored) != set(result) or any(
            not np.array_equal(stored[k], v) for k, v in result.items()
        ):
            raise ValueError("Merged teacher feature mismatch")
    receipt = meta | {
        "parts": [digest(path(i)) for i in range(len(parts))],
        "frames": int(result["frames"]),
        "result": digest(dst),
    }
    if which == "join":
        write_once(PROOF, receipt)
    elif receipt != committed(PROOF):
        raise ValueError("Changed teacher extraction evidence")
    print(which, len(sizes), int(result["frames"]), digest(PROOF))


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "part", choices=["join", "verify", *map(str, range(len(SPEC["process_groups"])))]
    )
    run(parser.parse_args().part)
