import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import v6_cafe as cafe
from scripts.v6_cache import cached, digest, save

ARM = "emotion2vec_base"
BLOCK = 140


def order(lengths, limit=BLOCK):
    buckets = defaultdict(list)
    for i, n in enumerate(lengths):
        buckets[n].append(i)
    result = []
    for n, ids in sorted(buckets.items()):
        if n < 1 or len(ids) > limit:
            raise ValueError("No valid partition retaining equal-length groups")
        if not result or len(result[-1]) + len(ids) > limit:
            result.append([])
        result[-1].extend(ids)
    return result


def assemble(lengths, chunks):
    bank = cafe.features.Bank(lengths, 768)
    for ids, sizes, values in chunks:
        if (
            not np.array_equal(sizes, bank.lengths[ids])
            or values.dtype != np.float16
            or values.shape != (int(sizes.sum()), 768)
        ):
            raise ValueError("Incompatible teacher states")
        offset = 0
        for i, n in zip(ids, sizes, strict=True):
            bank.add([i], values[None, offset : offset + n])
            offset += n
    return bank.finish()


def inputs(method):
    stamp = cafe.arm_source(ARM) | {"method": method}
    lock = json.loads(cafe.INPUTS.read_bytes())
    if (
        method not in cafe.METHODS
        or lock["reader"] != cafe.committed(Path("scripts/v6_cafe.py"))
        or lock["plan"] != cafe.committed(cafe.PLAN)
        or lock["file"] != digest(cafe.WAVS)
        or any(digest(Path(p)) != sha for p, sha in cafe.SPEC["fixed_files"].items())
    ):
        raise ValueError("CaFE input changed")
    return stamp


def pieces(method, stamp, lengths):
    root = cafe.ROOT / method / "teacher_parts"
    for k, ids in enumerate(order(lengths)):
        part = root / f"{k:02}.npz"
        yield part, stamp | {"block": ids, "program": digest(Path(__file__))}


def load_parts(parts):
    for part, identity in parts:
        if not cached(part, identity):
            raise ValueError(f"Incomplete teacher extraction {part}")
        with np.load(part, allow_pickle=False) as z:
            yield identity["block"], z["lengths"], z["states"]


def run(method, command):
    stamp = inputs(method)
    path = cafe.path(ARM, method)
    if cached(path, stamp):
        print("complete", method)
        return
    waves = list(cafe.recordings(method))
    lengths = np.array([1 + (len(w) - 400) // 320 for w in waves])
    parts = list(pieces(method, stamp, lengths))
    remaining = [(part, config) for part, config in parts if not cached(part, config)]
    print(method, "parts", len(parts), "remaining", len(remaining), flush=True)
    if command == "status":
        return
    if command == "merge":
        del waves
        save(path, stamp, assemble(lengths, load_parts(parts)))
        cafe.verified(ARM, method)
        return
    if not remaining:
        return
    import torch

    torch.set_num_threads(1)
    part, config = remaining[0]
    block = [waves[i] for i in config["block"]]
    del waves
    with torch.inference_mode():
        model = cafe.features.model_fn(ARM)
        raw = cafe.features.teacher_states(model, block)
    save(part, config, raw)
    print(part, len(block), raw["states"].shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=cafe.METHODS)
    parser.add_argument("command", choices=("status", "next", "merge"))
    options = parser.parse_args()
    run(options.method, options.command)
