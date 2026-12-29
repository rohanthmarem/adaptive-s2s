from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from adaptive_s2s.polyglot_mel import PER_TICK, StreamMel, unpack
from scripts.v6_cache import cached, digest, save

PLAN = Path("experiments/encoder_v6/polyglot_plan.json")
INPUTS = PLAN.with_name("polyglot_inputs.json")
ROOT = Path("out/encoder_v6/polyglot")
PACKS = ROOT / "train"
BASE = ROOT / "base"
MEL = "preprocessor_config.json"
FILES = [
    PLAN,
    Path("scripts/v6_polyglot_inputs.py"),
    Path("scripts/v6_polyglot_source.py"),
    Path("src/adaptive_s2s/polyglot_mel.py"),
    Path("scripts/v6_gated_features.py"),
    Path("scripts/train_causal_v4.py"),
    Path("scripts/v6_cache.py"),
]


def guard():
    from scripts.v6_prosem import committed as sha
    from scripts.v6_rav_ratings_data import committed

    plan = committed(PLAN)
    if (
        plan["study"] != "polyglot_stream"
        or plan["version"] != 1
        or any(sha(PLAN.with_name(k)) != h for k, h in plan["pins"].items())
    ):
        raise ValueError("Unregistered multilingual encoder protocol")
    return plan, {str(f): sha(f) for f in FILES}


def frontend(path, info):
    if path.is_symlink() or path.stat().st_size != info["bytes"] or digest(path) != info["sha256"]:
        raise ValueError("Whisper preprocessing metadata changed")
    data = json.loads(path.read_bytes())
    if [data[k] for k in ("sampling_rate", "feature_size", "hop_length", "n_fft")] != [
        16000,
        80,
        160,
        400,
    ]:
        raise ValueError("Incompatible Whisper feature shape")
    return StreamMel(np.asarray(data["mel_filters"], dtype=np.float32))


def counts(ticks, settings):
    if (
        ticks.ndim != 1
        or ticks.dtype != np.int64
        or not len(ticks)
        or ticks.min() < 1
        or ticks.max() > 64
        or len(ticks) != settings["rows"]
        or int(ticks.sum()) != settings["ticks"]
        or int(ticks.sum()) * PER_TICK != settings["mel_frames"]
    ):
        raise ValueError("Invalid recorded training lengths")


def part(path, ticks, meta, reader=None, model=None):
    marker = path.with_suffix(".json")
    if path.is_symlink() or marker.is_symlink():
        raise ValueError("Expected regular training files")
    if path.exists() or marker.exists():
        if not cached(path, meta):
            raise ValueError("Mismatched or incomplete mel pack")
    elif reader is None or model is None:
        raise ValueError("Missing mel pack")
    else:
        from scripts.v6_polyglot_source import stream_pack

        save(path, meta, stream_pack(model, reader(), ticks))
    with np.load(path, allow_pickle=False) as z:
        unpack(z, ticks)
    return digest(path)


def build(seconds, verify=False):
    from scripts import v6_polyglot_source as wf
    from scripts.v6_rav_ratings_data import committed, write_once

    start = time.monotonic()
    settings, files = guard()
    if not verify and INPUTS.exists():
        raise ValueError("Training inputs already frozen")
    parent = committed(wf.INPUTS)
    if any(digest(Path(k)) != sha for k, sha in parent["pins"].items()):
        raise ValueError("Source waveform attestation changed")
    rows, ids, ticks = wf.selection()
    counts(ticks, settings["training"])
    if (
        digest(wf.META) != parent["split"]
        or len(ids) != parent["n"]
        or int(ticks.sum()) * 4 != parent["frames"]
    ):
        raise ValueError("Unmatched training actors or frame population")
    model = frontend(BASE / MEL, settings["backbone"]["files"][MEL])
    read = None if verify else wf.pcm_reader(rows)
    groups = wf.spans(ticks, 16384)
    packs = {}
    for i, (a, b) in enumerate(groups):
        if not verify and time.monotonic() - start >= seconds:
            print("Paused", i, len(groups), flush=True)
            return False
        path = PACKS / f"mel_{i:03d}.npz"
        meta = {"pins": files, "range": [a, b], "split": parent["split"]}

        def reader(selection=ids[a:b]):
            return (read(k) for k in selection)

        packs[path.name] = part(path, ticks[a:b], meta, None if verify else reader, model)
        print("Verified" if verify else "Packed", i + 1, len(groups), b, flush=True)
    if {p.name for p in PACKS.iterdir()} != set(packs) | {Path(p).stem + ".json" for p in packs}:
        raise ValueError("Foreign training files")
    result = {
        "pins": files,
        "split": parent["split"],
        "files": packs,
        "rows": len(ids),
        "ticks": int(ticks.sum()),
        "width": 80,
        "precision": "float16",
    }
    if verify:
        if committed(INPUTS) != result:
            raise ValueError("Training data changed")
    else:
        write_once(INPUTS, result)
    print(
        "Verified" if verify else "Locked",
        digest(INPUTS),
        len(ids),
        round(time.monotonic() - start, 3),
    )
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--seconds", type=int, default=600)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("Expected a positive build budget")
    build(args.seconds, args.verify)
