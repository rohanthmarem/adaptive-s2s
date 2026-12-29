from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from adaptive_s2s import deep_voice as deep
from adaptive_s2s import gated_wave as wave
from scripts import run_v6_deep_voice as job
from scripts import v6_deep_voice_check as check
from scripts import v6_gated_pool as prior
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

SPEC = job.PLAN.with_name("deep_reader_plan.json")
PLAN = json.loads(SPEC.read_bytes())
INPUTS = SPEC.with_name("deep_reader_inputs.json")
FIT = SPEC.with_name("deep_reader_fit.json")
PRED = SPEC.with_name("deep_reader_predictions.json")
OUT = SPEC.with_name("deep_reader_test.json")
ROOT = job.ROOT / "pool"
audio = prior.audio
DEV = prior.DEV
ARMS = job.gpu.ARMS
REUSED = ("small", "wide_delta", "wf8", "wf16")
HIGH = tuple(arm + str(k) for arm in ARMS for k in (20, 24))
ACOUSTIC = (*REUSED[2:], *HIGH)
WIDTHS = {k: prior.WIDTHS[k] for k in REUSED} | dict.fromkeys(HIGH, 2048)


def protocol():
    design = job.design()["readout"]
    base = prior.protocol()
    if (
        committed(SPEC) != PLAN
        or PLAN["selection"] != base["selection"]
        or PLAN["limits"] != prior.LIMITS
        or PLAN["primary"] != design["primary"]
        or PLAN["views"]["pair"] != design["layers"]
        or PLAN["gates"]["vs"] != design["baseline"]
        or PLAN["gates"]["positive_lower"] != design["positive_ci_against"]
        or PLAN["gates"]["material"] != -design["delta"]
        or PLAN["upgrade_default"]
        or list(PLAN["views"])
        != ["pair", "acted", "aligned", "earlier", "acted_early", "aligned_early"]
        or list(PLAN["views"].values())
        != [[*REUSED, tag + str(k)] for k in (24, 20) for tag in ARMS]
    ):
        raise ValueError("Changed upper layer listener design")
    return PLAN


def require(split, build):
    if split not in (DEV, *audio.DOMAINS):
        raise ValueError("Unknown cohort")
    if split != DEV and (not FIT.is_file() or set(committed(FIT)["models"]) != set(PLAN["views"])):
        raise ValueError("Unsealed development selection")
    if build and ((INPUTS.exists() or FIT.exists()) if split == DEV else PRED.exists()):
        raise ValueError("Sealed speech observations")


def identical_prefix(first, other):
    if first.shape != other.shape:
        return False
    a, b = first.state_dict(), other.state_dict()
    return a.keys() == b.keys() and all(
        x.data_ptr() == b[k].data_ptr() or torch.equal(x, b[k]) for k, x in a.items()
    )


def divide(models, cut):
    if set(models) != set(ARMS):
        raise ValueError("Require all trained branches")
    low = None
    tails = {}
    for key in ARMS:
        current, tail = deep.split(models[key], cut)
        if low is None:
            low = current
        elif not identical_prefix(low, current):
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
    saved = committed(check.CHECK)
    path = job.data.prior.frozen()
    if digest(path) != saved["prefix"]:
        raise ValueError("Changed frozen base")
    base = torch.load(path, map_location="cpu", weights_only=True)
    updates = {
        tag: torch.load(root / f"{tag}.pt", map_location="cpu", weights_only=True) for tag in ARMS
    }
    state = check.proof.pretrained()
    stem = check.proof.stem(state)
    teacher = wave.GatedContext.from_ssl(state, job.gpu.GEOMETRY)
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
            x.shape != (rows, width) or x.dtype != np.float32 or not np.isfinite(x).all()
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
        x = pad_sequence([torch.from_numpy(parts[i]).float() for i in group], batch_first=True)
        lengths = audio.valid_ticks(ticks[group]) * 4
        n = torch.from_numpy(lengths)
        first, last = low(x, n)
        layout = deep.attention(low, last, n)
        states = [first, last]
        for branch in ARMS:
            states.extend(tails[branch](last, layout))
        for tag, state in zip(ACOUSTIC, states, strict=True):
            if state.shape != (*x.shape[:2], width // 2) or state.dtype != torch.float32:
                raise ValueError("Wrong speech feature shape")
            values[tag][group] = audio.src.features.pool(
                state[~layout.padding.squeeze(-1)].numpy(), lengths
            )
    validate(values, len(parts), width)
    return values


def provenance(split):
    protocol()
    saved = committed(check.CHECK)
    errors = saved["max_errors"]
    if (
        saved["model"] != sha(Path("src/adaptive_s2s/deep_voice.py"))
        or saved["fit"] != sha(job.FIT)
        or saved["verification"] != sha(Path("scripts/v6_deep_voice_check.py"))
        or set(errors) != set(ARMS)
        or any(
            any(item[key])
            for item in errors.values()
            for key in ("reset", "future", "reader", "split", "low")
        )
    ):
        raise ValueError("Missing verified causal checkpoint")
    before = prior.INPUTS if split == DEV else prior.PRED
    files = [SPEC, job.PLAN, job.FIT, check.CHECK, before, Path("scripts/v6_deep_voice_pool.py")]
    if split != DEV:
        files.append(FIT)
    return {"chain": prior.stamp(split, "wf"), "sources": {str(p): sha(p) for p in files}}


def read_chunk(path, marker, build, read, cache):
    values = audio.block(path, marker, build)
    if values is None:
        stem, low, tails = cache
        ticks = np.array(marker["ticks"], np.int64)
        x = audio.convolve(read(), ticks, stem, "cpu", prior.LIMITS["batch"])
        new = encode(low, tails, x, ticks)
        validate(new, len(marker["ticks"]))
        save(path, marker, new)
        values = audio.block(path, marker, False)
        if any(not np.array_equal(v, values[k]) for k, v in new.items()):
            raise ValueError("Lossy statistics snapshot")
    validate(values, len(marker["ticks"]))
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
            if not len(names) or len(set(names)) != len(names) or len(names) != len(ticks):
                raise ValueError("Incomplete or duplicate source rows")
            for i in range(0, len(names), prior.LIMITS["samples"]):
                j = min(len(names), i + prior.LIMITS["samples"])
                marker = meta | {
                    "ids": audio.italy.key(names[i:j]),
                    "ticks": audio.valid_ticks(ticks[i:j]).tolist(),
                    "group": group,
                    "offset": offset,
                }
                path = ROOT / split / f"{offset:05d}.npz"
                pending = build and not path.exists() and not path.with_suffix(".json").exists()
                if pending and seconds is not None and time.monotonic() - started >= seconds:
                    print("Paused", split, offset, flush=True)
                    return None
                if pending and cache is None:
                    cache = network()
                values = read_chunk(path, marker, build, partial(read, i, j), cache)
                inventory[path.name] = digest(path)
                for key, v in values.items():
                    table[key].append(v)
                offset += j - i
                if pending:
                    print(split, offset, round(time.monotonic() - started, 2), flush=True)
    del cache
    require(split, build)
    if provenance(split) != meta or not offset:
        raise ValueError("Inputs changed or incomplete")
    data = {key: np.concatenate(xs) for key, xs in table.items()}
    validate(data, offset)
    return data, {"inputs": meta, "rows": offset, "parts": inventory}


def combine(split):
    values, record = collect(split)
    expected = committed(prior.INPUTS) if split == DEV else committed(prior.PRED)["sources"][split]
    if expected["rows"] != record["rows"] or any(
        audio.src.array_hash(values[k]) != expected["hashes"][k] for k in REUSED[2:]
    ):
        raise ValueError("Lower taps differ from the frozen training prefix")
    old, source = prior.existing.sources(split)
    if source != expected["original"]:
        raise ValueError("Anchor speech or row order changed")
    values.update({k: old[k] for k in REUSED[:2]})
    if set(values) != set(WIDTHS) or any(
        x.shape != (record["rows"], WIDTHS[k]) or x.dtype != np.float32 or not np.isfinite(x).all()
        for k, x in values.items()
    ):
        raise ValueError("Invalid feature coverage")
    hashes = {k: audio.src.array_hash(v) for k, v in values.items()}
    if any(hashes[k] != expected["hashes"][k] for k in REUSED):
        raise ValueError("Shared features differ")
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
