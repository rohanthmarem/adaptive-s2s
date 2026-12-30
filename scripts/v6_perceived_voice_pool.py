from __future__ import annotations

import argparse
import json
import tempfile
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from adaptive_s2s import deep_voice as deep
from adaptive_s2s import gated_wave as wave
from adaptive_s2s import voice_directions as vectors
from scripts import run_v6_perceived_voice as job
from scripts import v6_consensus_reader as ancestors
from scripts import v6_deep_voice_pool as old
from scripts import v6_gated_pool as prior
from scripts import v6_perceived_voice_fidelity as check
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

SPEC = job.PLAN
PLAN = json.loads(SPEC.read_bytes())["readout"]
INPUTS = SPEC.with_name("perceived_voice_features.json")
FIT = SPEC.with_name("perceived_voice_fit.json")
PRED = SPEC.with_name("perceived_voice_predictions.json")
OUT = SPEC.with_name("perceived_voice_test.json")
ROOT = job.ROOT / "pool"
audio = prior.audio
DEV = prior.DEV
ARMS = job.gpu.ARMS
REUSED = (*prior.PLAN["views"]["late"], "pair24")
HIGH = ("contrast20", *(name + "24" for name in ARMS))
ACOUSTIC = ("wf8", "wf16", *HIGH)
WIDTHS = {k: prior.WIDTHS[k] for k in REUSED[:-1]} | dict.fromkeys(
    ("pair24", *HIGH), 2048
)


def protocol():
    registered = job.design()["readout"]
    previous = old.protocol()
    suffixes = {arm: arm + "24" for arm in ARMS} | {
        "earlier": "contrast20",
        "previous": "pair24",
    }
    if (
        registered != PLAN
        or PLAN["selection"] != previous["selection"]
        or PLAN["domains"] != list(audio.DOMAINS)
        or PLAN["primary"] != "contrast.self"
        or PLAN["views"]
        != {k: ["small", "wide_delta", "wf12", "wf16", v] for k, v in suffixes.items()}
        | {"late": prior.PLAN["views"]["late"]}
        or set(WIDTHS) != set().union(*PLAN["views"].values())
        or prior.LIMITS != previous["limits"]
    ):
        raise ValueError("Unregistered perceptual speech inputs")
    return PLAN


def require(split, build):
    if split not in (DEV, *audio.DOMAINS):
        raise ValueError("Unknown cohort")
    if split != DEV and (
        not FIT.is_file() or set(committed(FIT)["models"]) != set(PLAN["views"])
    ):
        raise ValueError("Unsealed development selection")
    if build and ((INPUTS.exists() or FIT.exists()) if split == DEV else PRED.exists()):
        raise ValueError("Sealed speech observations")


def divide(models, cut):
    if set(models) != set(ARMS):
        raise ValueError("Require all trained branches")
    low = None
    tails = {}
    for key in ARMS:
        current, tail = deep.split(models[key], cut)
        if low is None:
            low = current
        elif not old.identical_prefix(low, current):
            raise ValueError("Suffixes trained on different lower weights")
        tails[key] = tail
    return low, tails


def components(teacher, base, updates):
    models = {}
    cut = teacher.shape.taps[-3]
    for tag in ARMS:
        model = deep.extend(teacher, base, cut)
        wave.load_adaptation(model, updates[tag])
        models[tag] = model.requires_grad_(False).eval()
    return divide(models, cut)


def network():
    root = job.frozen()
    saved = check.accepted()
    path = job.data.old.prior.frozen()
    if digest(path) != saved["prefix"]:
        raise ValueError("Changed frozen base")
    base = torch.load(path, map_location="cpu", weights_only=True)
    updates = {
        tag: torch.load(root / f"{tag}.pt", map_location="cpu", weights_only=True)
        for tag in ARMS
    }
    state = check.numeric.proof.pretrained()
    stem = check.numeric.proof.stem(state)
    teacher = wave.GatedContext.from_ssl(state, job.gpu.old.GEOMETRY)
    low, tails = components(teacher, base, updates)
    del state, teacher, updates, base
    wave.merge(low)
    for branch in tails.values():
        wave.merge(branch)
    return stem, low, tails


def validate(values, rows, width=2048):
    if (
        set(values) != set(ACOUSTIC)
        or rows <= 0
        or any(
            x.shape != (rows, width)
            or x.dtype != np.float32
            or not np.isfinite(x).all()
            for x in values.values()
        )
    ):
        raise ValueError("Incomplete hidden-state statistics")


@torch.inference_mode()
def encode(low, tails, frames, ticks):
    if not low.causal or set(tails) != set(ARMS) or len(low.shape.taps) != 2:
        raise ValueError("Missing trained speech context")
    parts = audio.sequences(frames, ticks)
    width = 2 * low.shape.width
    values = {key: np.empty((len(parts), width), np.float32) for key in ACOUSTIC}
    for group in prior.batches(ticks):
        x = pad_sequence(
            [torch.from_numpy(parts[i]).float() for i in group], batch_first=True
        )
        lengths = audio.valid_ticks(ticks[group]) * 4
        n = torch.from_numpy(lengths)
        first, last = low(x, n)
        layout = deep.attention(low, last, n)
        states = {"wf8": first, "wf16": last}
        for branch in ARMS:
            middle, final = tails[branch](last, layout)
            if branch == "contrast":
                states["contrast20"] = vectors.direction(middle)
            states[branch + "24"] = vectors.direction(final)
        for tag, state in states.items():
            if (
                state.shape != (*x.shape[:2], width // 2)
                or state.dtype != torch.float32
            ):
                raise ValueError("Wrong speech feature shape")
            values[tag][group] = audio.src.features.pool(
                state[~layout.padding.squeeze(-1)].numpy(), lengths
            )
    validate(values, len(parts), width)
    return values


def provenance(split):
    protocol()
    check.accepted()
    files = [
        SPEC,
        job.FIT,
        check.MATH,
        check.CHECK,
        prior.INPUTS if split == DEV else prior.PRED,
        old.INPUTS if split == DEV else old.PRED,
        Path("scripts/v6_consensus_reader.py"),
        Path("scripts/v6_perceived_voice_pool.py"),
        Path("tests/test_v6_perceived_voice_pool.py"),
    ]
    if split != DEV:
        files.append(FIT)
    return {
        "chain": prior.stamp(split, "wf"),
        "sources": {str(p): sha(p) for p in files},
    }


def publish(folder, marker, values):
    if folder.exists():
        raise FileExistsError(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "pending"
        save(stage / "block.npz", marker, values)
        snapshot = audio.block(stage / "block.npz", marker, False)
        validate(snapshot, len(marker["ticks"]))
        if any(not np.array_equal(v, snapshot[k]) for k, v in values.items()):
            raise ValueError("Lossy speech snapshot")
        stage.rename(folder)


def read_chunk(folder, marker, read, cache):
    ticks = np.array(marker["ticks"], np.int64)
    if not folder.exists() and cache is not None:
        stem, low, tails = cache
        frames = audio.convolve(read(), ticks, stem, "cpu", prior.LIMITS["batch"])
        values = encode(low, tails, frames, ticks)
        validate(values, len(ticks))
        publish(folder, marker, values)
    values = audio.block(folder / "block.npz", marker, False)
    validate(values, len(ticks))
    return values


def collect(split, build=False, seconds=None):
    started = time.monotonic()
    require(split, build)
    meta = provenance(split)
    inventory = {}
    table = {key: [] for key in ACOUSTIC}
    cache = None
    offset = 0
    with prior.recordings(split) as groups:
        for group, (names, ticks, read) in enumerate(groups):
            if (
                not len(names)
                or len(set(names)) != len(names)
                or len(names) != len(ticks)
            ):
                raise ValueError("Incomplete or duplicate source rows")
            for i in range(0, len(names), prior.LIMITS["samples"]):
                j = min(len(names), i + prior.LIMITS["samples"])
                marker = meta | {
                    "ids": audio.italy.key(names[i:j]),
                    "ticks": audio.valid_ticks(ticks[i:j]).tolist(),
                    "group": group,
                    "offset": offset,
                }
                path = ROOT / split / f"{offset:05d}"
                pending = build and not path.exists()
                if (
                    pending
                    and seconds is not None
                    and time.monotonic() - started >= seconds
                ):
                    print("Paused", split, offset, flush=True)
                    return None
                if pending and cache is None:
                    cache = network()
                values = read_chunk(path, marker, partial(read, i, j), cache)
                inventory[path.name] = digest(path / "block.npz")
                if not build:
                    for key, v in values.items():
                        table[key].append(v)
                offset += j - i
                if pending:
                    print(
                        split, offset, round(time.monotonic() - started, 2), flush=True
                    )
    del cache
    require(split, build)
    if provenance(split) != meta or not offset:
        raise ValueError("Inputs changed or incomplete")
    record = {"inputs": meta, "rows": offset, "parts": inventory}
    if build:
        return None, record
    data = {key: np.concatenate(xs) for key, xs in table.items()}
    validate(data, offset)
    return data, record


def join(anchor, reference, added, rows):
    validate(added, rows)
    if rows != reference["rows"] or not set(REUSED).issubset(anchor):
        raise ValueError("Missing speech control or row")
    for name in REUSED:
        values = anchor[name]
        if (
            values.shape != (rows, WIDTHS[name])
            or values.dtype != np.float32
            or not np.isfinite(values).all()
            or audio.src.array_hash(values) != reference["hashes"].get(name)
            or (name in added and not np.array_equal(values, added[name]))
        ):
            raise ValueError(f"Different frozen speech input {name}")
    return {k: anchor[k] for k in REUSED} | {k: added[k] for k in HIGH}


def combine(split):
    require(split, False)
    anchor, reference = ancestors.features(split)
    added, record = collect(split)
    values = join(anchor, reference, added, record["rows"])
    hashes = {k: audio.src.array_hash(v) for k, v in values.items()}
    return values, record | {"hashes": hashes}


def development():
    data, record = combine(DEV)
    if record != committed(INPUTS):
        raise ValueError("Changed development sample")
    return data


def main(split, seconds):
    if split == "verify":
        print("Verified", len(development()["small"]), digest(INPUTS))
    elif split == "seal":
        require(DEV, True)
        _, record = combine(DEV)
        write_once(INPUTS, record)
        print("Sealed", record["rows"], digest(INPUTS))
    elif seconds <= 0:
        raise ValueError("Nonpositive extraction limit")
    else:
        result = collect(split, True, seconds)
        if result is not None:
            print("Complete", split, result[1]["rows"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=[DEV, *audio.DOMAINS, "seal", "verify"])
    parser.add_argument("--seconds", type=int, default=900)
    args = parser.parse_args()
    torch.set_num_threads(1)
    main(args.split, args.seconds)
