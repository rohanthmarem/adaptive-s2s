from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts import v6_chunk_features as audio
from scripts import v6_gated_compat as proof
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

META = audio.job.META
BASE = proof.ROOT / "features"
INPUTS = proof.SPEC.with_name("wf_inputs.json")
SOURCES = [
    proof.SPEC,
    proof.PARITY,
    Path("scripts/v6_gated_compat.py"),
    Path("scripts/v6_gated_features.py"),
    Path("src/adaptive_s2s/causal_frontend.py"),
    Path("src/adaptive_s2s/gated_wave.py"),
    Path("scripts/v6_chunk_features.py"),
    Path("scripts/train_causal_v4.py"),
    Path("scripts/v6_reference_vectors.py"),
    Path("scripts/v6_cache.py"),
]


def guard():
    plan = proof.protocol()
    result = committed(proof.PARITY)
    if (
        result["plan"] != sha(proof.SPEC)
        or result["source"] != plan["base"]["sha"]
        or min(result["parameters"].values()) < 4000000
        or any(result["future"] + result["reset"])
        or result["proof"] != sha(SOURCES[2])
        or result["model"] != sha(SOURCES[5])
    ):
        raise ValueError("Invalid conversion receipt")
    return plan


def indices(rows, split):
    seen = set()
    by_actor = {}
    selected = []
    if split not in ("training", "development"):
        raise ValueError("No test partition allowed")
    for i, row in enumerate(rows):
        actor = row["corpus"], row["speaker"]
        f = row["fold"]
        n = row["n_ticks"]
        if (
            actor[0] not in ("cremad", "ravdess")
            or not actor[1]
            or type(f) is not int
            or not -1 <= f <= 4
            or by_actor.setdefault(actor, f) != f
            or row["id"] in seen
            or type(n) is not int
            or not 1 <= n <= 64
        ):
            raise ValueError("Unknown split, duplicate recording or actor overlap")
        seen.add(row["id"])
        if 0 <= f < 4 + (split == "development"):
            selected.append(i)
    return selected


def spans(ticks, limit):
    ticks = audio.valid_ticks(ticks)
    if ticks.max() > limit:
        raise ValueError("Single sample above frame budget")
    offsets = []
    start = 0
    total = 0
    for i, n in enumerate(ticks):
        if total + n > limit:
            offsets.append((start, i))
            start = i
            total = 0
        total += int(n)
    return [*offsets, (start, len(ticks))]


def validate(path, ticks):
    with np.load(path, allow_pickle=False) as z:
        if sorted(z.files) != ["frames", "lengths"]:
            raise ValueError("Training frames and counts only")
        lengths = z["lengths"]
        if lengths.dtype != np.int64 or not np.array_equal(lengths, 4 * ticks):
            raise ValueError("Unexpected convolution lengths")
        audio.sequences(z["frames"], ticks)
    return digest(path)


def part(path, meta, ticks, builder):
    if path.exists() or path.with_suffix(".json").exists():
        if not cached(path, meta):
            raise ValueError("Refusing to alter sealed training frames")
    elif builder is None:
        raise ValueError("Missing locked frame file")
    else:
        frames = builder()
        audio.sequences(frames, ticks)
        save(path, meta, {"frames": frames, "lengths": 4 * ticks})
    return validate(path, ticks)


def selection():
    previous = committed(audio.job.INPUTS)
    if digest(META) != previous["split"]:
        raise ValueError("Frame manifest changed")
    rows = json.loads(META.read_bytes())
    ix = indices(rows, "training")
    ticks = np.array([rows[i]["n_ticks"] for i in ix], dtype=np.int64)
    if (len(rows), len(ix), 4 * ticks.sum()) != (8882, previous["n"], previous["frames"]):
        raise ValueError("Incomplete speaker split")
    return rows, ix, ticks


def pcm_reader(rows):
    from scripts.e2v_features import ROOT as teacher
    from scripts.train_causal_v4 import _load_audio_16k

    with np.load(teacher / "affect.npz", allow_pickle=False) as z:
        if not np.array_equal(z["ids"], [json.dumps(r["path"]) for r in rows]):
            raise ValueError("Expected reference recording order")
        hashes = z["hashes"]

    def read(i):
        row = rows[i]
        wave = _load_audio_16k(Path(row["path"]))
        if audio.src.array_hash(wave) != hashes[i]:
            raise ValueError("Audio has changed")
        return wave[: 1280 * row["n_ticks"]]

    return read


def build(seconds, verify):
    start = time.monotonic()
    cfg = guard()["data"]
    pins = {path.as_posix(): sha(path) for path in SOURCES}
    rows, ix, ticks = selection()
    max_bytes = cfg["part_limit_mib"] * 2**20
    if len(ix) != cfg["n"] or int(ticks.sum()) * 4 != cfg["frames"]:
        raise ValueError("Unexpected training counts")
    sealed = committed(INPUTS) if verify else None
    if not verify and INPUTS.exists():
        raise ValueError("Already sealed")
    chunks = spans(ticks, min((max_bytes - 16384) // 4104, 4096))
    if not verify:
        frontend = proof.stem(proof.pretrained())
        read = pcm_reader(rows)
    packs = {}
    for j, (a, b) in enumerate(chunks):
        if not verify and time.monotonic() - start >= seconds:
            print("Paused", j, len(chunks), flush=True)
            return
        path = BASE / f"features_{j:03}.npz"
        selected = ix[a:b]
        counts = ticks[a:b]

        def compute(ids=selected, n=counts):
            return audio.convolve([read(k) for k in ids], n, frontend, "cpu")

        meta = {"source": pins, "split": digest(META), "range": [a, b]}
        packs[path.name] = part(path, meta, counts, None if verify else compute)
        if path.stat().st_size > max_bytes:
            raise ValueError("Segment exceeds upload limit")
        if j % 4 == 0 or j + 1 == len(chunks):
            print(j + 1, len(chunks), b, round(time.monotonic() - start, 1), flush=True)
    result = {
        "n": len(ix),
        "frames": int(ticks.sum()) * 4,
        "split": digest(META),
        "pins": pins,
        "packs": packs,
        "width": 512,
        "dtype": "float16",
    }
    if verify:
        if sealed != result:
            raise ValueError("Training pack mismatched")
    else:
        write_once(INPUTS, result)
    print("Verified" if verify else "Sealed", digest(INPUTS), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--seconds", type=int, default=900)
    opts = parser.parse_args()
    torch.set_num_threads(1)
    build(opts.seconds, opts.verify)
