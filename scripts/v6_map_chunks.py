import argparse
import json

import numpy as np

from scripts.maptask_download import ROOT, WORK, checksum
from scripts.v6_map_audio import (
    BLOCK,
    DEST,
    FRONTEND,
    load_block,
    model_path,
    records,
    save_block,
    stamp_for,
)

SOURCE = ROOT / "experiments/encoder_v6/map_bridge_protocol.json"
PLAN = json.loads(SOURCE.read_bytes())
CHUNKS = WORK / "chunks"
ARM = {
    "timing": "frames",
    "prosody20": "frames",
    "frames": "frames",
    "v5": "v5",
    "unit232": "unit232",
    "medium232": "medium232",
    "alpha157": "alpha157",
    "joint20": "alpha157",
    "alpha157_reversed": "alpha157",
}
ALIASES = {"alpha157_exchanged": "alpha157", "alpha157_random": "alpha157"}


def stamps(digest, model):
    return {
        **stamp_for(digest, model_path(model, None)),
        "protocol": checksum(SOURCE),
        "chunker": checksum(ROOT / "src/adaptive_s2s/audio_hnet.py"),
        "processor": checksum(ROOT / "src/adaptive_s2s/map_bridge.py"),
    }


def chunks(part, arm):
    return CHUNKS / part / (ALIASES.get(arm, arm) + ".npz")


def build(part, arm):
    import torch

    from adaptive_s2s.map_bridge import prepare

    torch.set_num_threads(1)
    rows, digest = records(part)
    names = [row["id"] for row in rows]
    model = ARM[arm]
    source = stamp_for(digest, FRONTEND)
    encoder = stamp_for(digest, model_path(model, None))
    stamp = stamps(digest, model)
    path = chunks(part, arm)
    stride = PLAN["uniform_stride"]
    with np.load(DEST / part / "frames.npz") as f:
        if f["manifest"].item() != digest or not np.array_equal(f["ids"], names):
            raise ValueError("Invalid turn inventory")
        length = (f["length"] + stride - 1) // stride
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".chunks.npy")
    packed = None
    offset = 0
    for start in range(0, len(names), BLOCK):
        ix = slice(start, start + BLOCK)
        file = f"{start:05}.npz"
        raw = load_block(DEST / part / "frames" / file, names[ix], source)
        hidden = None
        if model != "frames":
            data = load_block(DEST / part / model / file, names[ix], encoder)
            if not np.array_equal(data["length"], raw["length"]):
                raise ValueError("Mismatched hidden lengths")
            hidden = data["hidden"]
        matrix, valid = prepare(raw, hidden, arm, stride)
        if not np.array_equal(valid.sum(1), length[ix]):
            raise ValueError("Unexpected chunk lengths")
        x = matrix[valid].numpy()
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite real chunks")
        if packed is None:
            packed = np.lib.format.open_memmap(
                tmp, mode="w+", shape=(int(length.sum()), x.shape[1]), dtype="f"
            )
        packed[offset : offset + len(x)] = x
        offset += len(x)
    if offset != len(packed):
        raise ValueError("Incomplete pack")
    save_block(path, {"length": length, "values": packed, "arm": arm}, names, stamp)
    print(part, arm, len(names), packed.shape, checksum(path), flush=True)
    del packed
    tmp.unlink()


def read(part, arm, ids):
    arm = ALIASES.get(arm, arm)
    _, digest = records(part)
    data = load_block(chunks(part, arm), ids, stamps(digest, ARM[arm]))
    if data["arm"].item() != arm:
        raise ValueError("Chunk arm mismatch")
    return data["values"], data["length"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parts", nargs="+", choices=["pilot", "train", "dev", "test"], required=True
    )
    parser.add_argument("--arms", nargs="+", choices=ARM, default=list(ARM))
    args = parser.parse_args()
    for arm in args.arms:
        for part in args.parts:
            build(part, arm)
