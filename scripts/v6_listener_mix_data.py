from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from scripts import run_v6_exits as prior
from scripts import v6_listener_mix_schedule as mix
from scripts import v6_mcae_score as mandarin
from scripts import v6_subesco_score as bengali
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

PLAN = prior.PLAN.with_name("listener_mix_plan.json")
SPEC = json.loads(PLAN.read_bytes())
LOCK = PLAN.with_name("listener_mix_inputs.json")
CONFIG = SPEC["schedule"]
FAMILIES = {"subesco": 9, "mcae": 10}
MAPPING = np.asarray(SPEC["projection"]["seven_to_eight"], dtype=np.int64)


@dataclass(frozen=True)
class External:
    name: str
    frames: np.ndarray
    ticks: np.ndarray
    intended: np.ndarray
    votes: np.ndarray
    keys: tuple


@dataclass(frozen=True)
class Combined:
    fields: dict
    source: np.ndarray
    groups: tuple
    removed: dict


def validate_plan():
    prior.checked_plan()
    if committed(PLAN) != SPEC or not np.array_equal(MAPPING, [0, 1, 2, 3, 4, 5, 7]):
        raise ValueError("Uncommitted mix protocol")
    for path, sha in SPEC["pins"].items():
        if digest(Path(path)) != sha:
            raise ValueError(f"Changed input {path}")
    if (
        CONFIG["base"] != prior.TRAIN
        or SPEC["order"] != bengali.SPEC["emotions"]
        or SPEC["order"] != mandarin.LABELS
    ):
        raise ValueError("Changed optimizer or seven-way class inventory")


def check_layout(frames, ticks):
    if (
        ticks.ndim != 1
        or len(ticks) == 0
        or ticks.dtype.kind not in "iu"
        or np.min(ticks) < 1
        or frames.shape != (4 * int(ticks.sum()), 42)
    ):
        raise ValueError("Incomplete sequence layout")
    return np.concatenate(([0], np.cumsum(ticks, dtype=np.int64) * 4))


def fingerprints(frames, ticks):
    offsets = check_layout(frames, ticks)
    if frames.dtype != np.int8:
        raise ValueError("Expected quantized features")
    return [
        hashlib.sha256(frames[left:right].tobytes()).hexdigest()
        for left, right in pairwise(offsets)
    ]


def external(name, rows, votes, banks, scale):
    columns = SPEC["new_sources"][name]["block"]
    keys = tuple((name, *(getattr(row, col) for col in columns)) for row in rows)
    ticks = []
    frames = []
    for raw in banks:
        x = raw["frames"]
        check_layout(x, raw["ticks"])
        if x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError("Expected finite source features")
        frames.append(np.rint(np.clip(x * scale, -127, 127)).astype(np.int8))
        ticks.append(raw["ticks"])
    block = External(
        name,
        np.concatenate(frames),
        np.concatenate(ticks),
        np.asarray([row.emotion for row in rows]),
        np.asarray(votes),
        keys,
    )
    check_external(block)
    return block


def check_external(block):
    n = len(block.ticks)
    y = block.intended
    p = block.votes
    counts = p.astype(np.float64) * SPEC["new_sources"][block.name]["ratings_per_row"]
    if (
        len(block.keys) != n
        or y.shape != (n,)
        or y.dtype.kind not in "iu"
        or p.shape != (n, 7)
        or any(not isinstance(k, tuple) or not k or k[0] != block.name for k in block.keys)
        or np.any(y < 0)
        or np.any(y >= 7)
        or not np.isfinite(p).all()
        or p.min() < 0
        or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-6)
        or not np.allclose(counts, np.rint(counts), rtol=0, atol=2e-6)
        or block.frames.dtype != np.int8
    ):
        raise ValueError("Inconsistent target or source block")
    check_layout(block.frames, block.ticks)


def records():
    for name, corpus, checkpoint in (
        ("subesco", bengali, bengali.AUDIT),
        ("mcae", mandarin, mandarin.data.AUDIT),
    ):
        rows, p, _, summary = corpus.population()
        files, blocks = corpus.data.manifest()
        if (
            summary != committed(checkpoint)
            or len(files) != SPEC["new_sources"][name]["rows"]
            or rows != [corpus.data.parse(path) for path in files]
        ):
            raise ValueError("Source no longer matches label audit")
        banks = (
            bengali.data.banks(blocks)
            if name == "subesco"
            else (mandarin.data.bank(block) for block in blocks)
        )
        yield external(name, rows, p, banks, prior.growth.SCHEMA["scale"])


def select(block, hashes, frequency, minimum):
    unique = np.array([frequency[x] == 1 for x in hashes])
    sizes = Counter(k for k, valid in zip(block.keys, unique, strict=True) if valid)
    keep = unique & np.array([sizes[k] >= 2 for k in block.keys])
    n = int(keep.sum())
    if n < minimum:
        raise ValueError("Too few rows left after duplicate screening")
    start = check_layout(block.frames, block.ticks)
    indices = np.flatnonzero(keep)
    votes = np.zeros((n, 8), dtype=block.votes.dtype)
    votes[:, MAPPING] = block.votes[keep]
    fields = {
        "frames": np.concatenate([block.frames[start[i] : start[i + 1]] for i in indices]),
        "ticks": block.ticks[keep],
        "classes": np.full(n, 7, dtype=np.int64),
        "votes": votes,
        "y": MAPPING[block.intended[keep]],
        "train": np.ones(n, dtype=bool),
    }
    return (
        fields,
        [block.keys[i] for i in indices],
        {"duplicates": int((~unique).sum()), "undersized": int(unique.sum()) - n},
    )


def assemble(original, blocks, minimum):
    if tuple(block.name for block in blocks) != tuple(FAMILIES):
        raise ValueError("Missing or unordered sources")
    train = original["train"]
    code = original["classes"]
    if set(code[train]) != {6, 7, 8} or set(code[~train]) != {6, 7, 8}:
        raise ValueError("Unknown prior source")
    frequency = Counter(fingerprints(original["frames"], original["ticks"]))
    hashes = {}
    for block in blocks:
        check_external(block)
        keys = fingerprints(block.frames, block.ticks)
        frequency.update(keys)
        hashes[block.name] = keys
    fields = [original]
    source = [np.where(train, code, 0)]
    groups = [None] * len(train)
    removed = {}
    for block in blocks:
        sample, eligible, removed[block.name] = select(
            block, hashes[block.name], frequency, minimum
        )
        fields.append(sample)
        source.append(np.full(len(eligible), FAMILIES[block.name]))
        groups.extend(eligible)
    joined = {k: np.concatenate([f[k] for f in fields]) for k in original}
    return Combined(joined, np.concatenate(source), tuple(groups), removed)


def fingerprint_array(x):
    key = hashlib.sha256()
    key.update(str((x.dtype.str, x.shape)).encode("ascii"))
    key.update(np.ascontiguousarray(x))
    return key.hexdigest()


def pack(combined, config):
    seeds = config["base"]["seeds"]
    rotations = np.stack([mix.rotation(combined.groups, config, seed) for seed in seeds])
    payload = combined.fields | {"source": combined.source, "rotation": rotations}
    return payload, {
        "rows": {
            str(k): int(n)
            for k, n in zip(*np.unique(combined.source, return_counts=True), strict=True)
        },
        "ticks": {
            str(k): int(combined.fields["ticks"][combined.source == k].sum())
            for k in np.unique(combined.source)
        },
        "removed": combined.removed,
        "array_sha256": {k: fingerprint_array(x) for k, x in payload.items()},
        "donors": {str(seed): mix.pin(r) for seed, r in zip(seeds, rotations, strict=True)},
        "groups": len(set(combined.groups) - {None}),
    }


def readout(source, config):
    book = {}
    for seed in config["base"]["seeds"]:
        sample = mix.schedule(config, source, seed)
        book[str(seed)] = {
            "counts": {str(k): v for k, v in sample.counts.items()},
            "distinct": {str(k): v for k, v in sample.distinct.items()},
            "permutations": [mix.pin(order) for order in sample.draws],
            "weights": fingerprint_array(sample.weight),
        }
    return book


def build(original=None):
    validate_plan()
    if original is None:
        original = prior.growth.examples()[0]
    data = assemble(original, tuple(records()), SPEC["integrity"]["min_external_rows"])
    payload, summary = pack(data, CONFIG)
    sample = prior.gpu.listener.Examples(data.fields, "mixed", "cpu")
    if not np.array_equal(sample.dev, np.flatnonzero(data.source == 0)):
        raise ValueError("Validation slice drift")
    return payload, summary | {
        "plan": digest(PLAN),
        "code": {p.name: digest(p) for p in (Path(__file__), Path(mix.__file__))},
        "schedules": readout(data.source, CONFIG),
    }


def verified(original=None):
    expected = committed(LOCK)
    payload, summary = build(original)
    if summary != expected:
        raise ValueError("Changed mixture, rotations or update schedule")
    return payload, summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["build", "verify"])
    if cli.parse_args().stage == "build":
        _, report = build()
        write_once(LOCK, report)
    else:
        _, report = verified()
    print(report["rows"], report["removed"], report["groups"])
