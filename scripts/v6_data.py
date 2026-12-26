import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from e2v_features import CACHE, ROOT, WEIGHTS, datasets, digest, load_features

WORK = Path("out/encoder_v6")


def pack(path, rows, frames, teacher, extra=None):
    if {r["split"] for r in rows} != {"train", "validation"}:
        raise ValueError("Training packages must exclude test clips")
    lengths = np.array([r["n_ticks"] for r in rows])
    valid = np.arange(frames.shape[1])[None] < lengths[:, None] * 4
    compact = np.rint(np.clip(frames[valid].astype(np.float32), -4, 4) * 31.75).astype(np.int8)
    fields = dict(
        frames=compact,
        ticks=lengths,
        train=np.array([r["split"] == "train" for r in rows]),
        classes=np.array([r["n_classes"] for r in rows]),
        y=np.array([r["label_idx"] for r in rows]),
        votes=np.array([r["soft_target"] for r in rows], np.float32),
        teacher=teacher.astype(np.float16),
        ids=np.array([r["id"] for r in rows]),
        sha=np.array(WEIGHTS),
    )
    if extra:
        fields.update(extra)
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, **fields)
    print(path, digest(path), path.stat().st_size, flush=True)


def aligned():
    clips, _, _ = datasets()
    keys = [r["path"] for r in clips]
    teacher = load_features("affect", keys)
    with np.load(ROOT / "causal_affect.npz") as causal, np.load(ROOT / "affect.npz") as ssl:
        if not np.array_equal(causal["ids"], ssl["ids"]) or not np.array_equal(causal["hashes"], ssl["hashes"]):
            raise ValueError("Teacher audio differs from baseline")
    frames = np.load(CACHE / "affect_x20_f16.npy", mmap_mode="r")
    ticks = np.load(CACHE / "affect_mask.npy").sum(1)
    if not np.array_equal(ticks, [r["n_ticks"] for r in clips]):
        raise ValueError("Incorrect number of ticks")
    return clips, frames, teacher


def build(target):
    clips, frames, teacher = aligned()
    dev = [i for i, r in enumerate(clips) if r["split"] != "test"]
    rows = [clips[i] for i in dev]
    pack(target, rows, frames[dev], teacher[dev])
    print(json.dumps({"speaker_split": hashlib.sha256(json.dumps([(r["id"], r["split"]) for r in clips]).encode()).hexdigest()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=WORK / "development.npz")
    build(parser.parse_args().out)
