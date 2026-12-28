from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from adaptive_s2s import listener_reference as features
from scripts import run_v6_listener as growth
from scripts import v6_listener_inputs as inputs
from scripts import v6_resolution_bank as resolution
from scripts import v6_speaker_groups as groups
from scripts import v6_speaker_history as prior
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

PLAN = growth.PLAN.with_name("listener_reference_plan.json")
DESIGN = json.loads(PLAN.read_bytes())
ARM = DESIGN["embeddings"]["models"]
SET = DESIGN["population"]
ROOT = growth.data.BASE / "listener_reference"
TRAIN = ROOT / "development.npz"
LOCK = PLAN.with_name("listener_reference_inputs.json")
FIT = PLAN.with_name("listener_reference_dev.json")
CODES = {"cremad": 6, "italian": 7, "ravdess": 8}


def validate_speakers(actors, train, codes):
    if (
        train.dtype.kind != "b"
        or train.ndim != 1
        or train.shape != actors.shape
        or train.shape != codes.shape
        or not set(codes) <= set(CODES.values())
    ):
        raise ValueError("Unaligned speaker labels")
    key = list(zip(actors, codes, strict=True))
    if {k for k, t in zip(key, train, strict=True) if t} & {
        k for k, t in zip(key, train, strict=True) if not t
    }:
        raise ValueError("Cross-split speaker")


def dequantize(raw):
    if raw.dtype != np.int8 or growth.SCHEMA["scale"] != 31.75:
        raise ValueError("Unexpected acoustic precision")
    return raw.astype(np.float32) / growth.SCHEMA["scale"]


@torch.inference_mode()
def reduce_bank(frames, ticks, encode, batch_size=16):
    if (
        ticks.ndim != 1
        or ticks.dtype.kind not in "iu"
        or not len(ticks)
        or ticks.min() <= 0
        or frames.shape != (int(ticks.sum()) * 4, 42)
        or frames.dtype != np.float32
        or not np.isfinite(frames).all()
        or batch_size < 1
    ):
        raise ValueError("Invalid turn boundaries")
    counts = ticks.astype(np.int64)
    if encode is None:
        return features.pool(frames, 4 * counts)
    raw = torch.from_numpy(frames).split((counts * 4).tolist())
    order = counts.argsort(kind="stable")
    output = None
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        x = pad_sequence([raw[i] for i in idx], batch_first=True)
        hidden = encode(x)
        if (
            hidden.ndim != 3
            or hidden.shape[:2] != (len(idx), x.size(1) // 4)
            or hidden.size(-1) < 1
            or not torch.isfinite(hidden).all()
        ):
            raise ValueError("Expected finite 80 ms states")
        valid = torch.arange(hidden.size(1))[None, :] < torch.from_numpy(counts[idx])[:, None]
        summary = features.pool(hidden[valid].float().numpy(), counts[idx])
        if output is None:
            output = np.empty((len(ticks), summary.shape[1]), np.float32)
        output[idx] = summary
    return output


def split_metadata():
    if (
        committed(PLAN) != DESIGN
        or list(prior.DOMAINS) != SET["sources"]
        or prior.PANEL["salts"] != SET["order_seeds"]
        or SET["history"] != prior.LIMIT
    ):
        raise ValueError("Changed history protocol")
    return {
        "plan": digest(PLAN),
        "prior": digest(prior.PLAN),
        "extractor": digest(Path(__file__)),
        "features": digest(Path(features.__file__)),
        "grouping": digest(Path(groups.__file__)),
        "history": digest(Path(prior.__file__)),
        "held_indices": digest(inputs.LOCK),
        "training": digest(Path(growth.__file__)),
    }


def array_hash(a):
    x = np.ascontiguousarray(a)
    return hashlib.sha256(memoryview(x).cast("B")).hexdigest()


def prepare():
    meta = split_metadata()
    raw, counts = growth.examples()
    keys, train, codes = groups.inventory(growth, raw)
    if (
        int(train.sum()) != SET["train"]
        or int((~train).sum()) != SET["dev"]
        or sum(inputs.COUNTS[k] for k in SET["sources"]) != SET["held"]
        or [CODES[k[0]] for k in keys] != codes.tolist()
    ):
        raise ValueError("Changed listening inventory")
    speakers = np.array([str(k[1]) for k in keys])
    validate_speakers(speakers, train, codes)
    parts = prior.panel(True)
    dev_history = np.full((len(SET["order_seeds"]), SET["dev"], prior.LIMIT), -1, np.int32)
    for d, m in parts.items():
        where = m["where"]
        if not np.array_equal(
            where, np.flatnonzero(codes[~train] == CODES[d])
        ) or not np.array_equal(raw["votes"][~train][where], m["votes"]):
            raise ValueError("Development chronology no longer matches")
        hist = m["self"]
        dev_history[:, where] = np.where(hist < 0, -1, where[hist])
    _, groups_idx = np.unique(speakers, return_inverse=True)
    data = {**raw, "actor": groups_idx.astype(np.int32), "history": dev_history}
    signature = meta | {
        "arrays": {key: array_hash(a) for key, a in data.items()},
        "dev": prior.identity(parts),
        "groups": prior.sha(keys),
    }
    if not cached(TRAIN, signature):
        if LOCK.exists():
            raise ValueError("Development vectors changed")
        save(TRAIN, signature, data)
    receipt = {"inputs": signature, "sha": digest(TRAIN), "counts": counts}
    write_once(LOCK, receipt)
    return counts


def development(include_frames=False):
    inventory = committed(LOCK)
    meta = inventory["inputs"]
    if (
        any(meta[k] != v for k, v in split_metadata().items())
        or not cached(TRAIN, meta)
        or digest(TRAIN) != inventory["sha"]
    ):
        raise ValueError("Unverified development features")
    with np.load(TRAIN, allow_pickle=False) as data:
        return {k: data[k] for k in data.files if k != "frames" or include_frames}


def extraction(arm):
    if arm not in ARM:
        raise ValueError("Unknown arm")
    stamp = resolution.experiment(arm)
    keep = {"checkpoint", "detail", "report", "frontend", "runtime", "extractor", "models"}
    return {k: v for k, v in stamp.items() if k in keep}


def encoder(arm):
    if arm == "causal42":
        return None
    if arm in resolution.job.ARMS:
        model = resolution.seal.load_encoder(arm)
        return lambda x: model.encode(x, condition=arm)[0]
    return resolution.language.model_fn(arm)


def path_for(arm, split):
    if arm not in ARM or split not in ("development", *SET["sources"]):
        raise ValueError("Invalid model or split")
    return ROOT / split / (arm + ".npz")


def signature(arm, split):
    return split_metadata() | {
        "arm": arm,
        "split": split,
        "checkpoint": extraction(arm),
        "inputs": digest(LOCK),
        "inventory": digest(inputs.LOCK),
    }


def read(arm, split, expected=None):
    path = path_for(arm, split)
    if (expected is not None and digest(path) != expected) or not cached(
        path, signature(arm, split)
    ):
        raise ValueError("Stale reference vectors")
    with np.load(path, allow_pickle=False) as z:
        values = z["values"]
    n = SET["train"] + SET["dev"] if split == "development" else inputs.COUNTS[split]
    if (
        values.ndim != 2
        or values.dtype != np.float32
        or len(values) != n
        or not np.isfinite(values).all()
    ):
        raise ValueError("Malformed pooled states")
    return values


def run(arm, held):
    if held:
        committed(FIT)
    selected = SET["sources"] if held else ["development"]
    stamps = {s: signature(arm, s) for s in selected}
    model = None
    for split in selected:
        start = time.monotonic()
        path = path_for(arm, split)
        if not cached(path, stamps[split]):
            if path.exists() or (not held and FIT.exists()):
                raise ValueError("Previously captured vectors differ")
            if held:
                raw = inputs.load(split, committed(inputs.LOCK))
                x = raw["frames"]
            else:
                raw = development(True)
                x = dequantize(raw.pop("frames"))
            if model is None:
                model = encoder(arm)
            value = reduce_bank(x, raw["ticks"], model)
            del x, raw
            save(path, stamps[split], {"values": value})
        print(arm, split, read(arm, split).shape, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=[*ARM, "prepare", "verify"])
    cli.add_argument("--held", action="store_true")
    args = cli.parse_args()
    if args.arm == "prepare":
        print(prepare())
    elif args.arm == "verify":
        print(len(development()["train"]))
    else:
        run(args.arm, args.held)
