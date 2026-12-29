from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from adaptive_s2s.polyglot_mel import MELS, PER_TICK, TICK

META = Path("out/causal_prosody_v4/cache/affect_meta.json")
INPUTS = Path("experiments/encoder_v6/wf_inputs.json")
INDEX = Path("out/e2v_study/affect.npz")


def select(rows):
    actors = {}
    unique = set()
    ids = []
    for i, row in enumerate(rows):
        actor = (row["corpus"], row["speaker"])
        fold = row["fold"]
        ticks = row["n_ticks"]
        if (
            actor[0] not in ("cremad", "ravdess")
            or not actor[1]
            or type(fold) is not int
            or not -1 <= fold <= 4
            or actors.setdefault(actor, fold) != fold
            or row["id"] in unique
            or type(ticks) is not int
            or not 1 <= ticks <= 64
        ):
            raise ValueError("Invalid recording split or actor overlap")
        unique.add(row["id"])
        if 0 <= fold < 4:
            ids.append(i)
    return ids, np.array([rows[i]["n_ticks"] for i in ids], np.int64)


def selection():
    rows = json.loads(META.read_bytes())
    if len(rows) != 8882:
        raise ValueError("Incomplete recording manifest")
    return rows, *select(rows)


def spans(ticks, limit):
    if (
        ticks.ndim != 1
        or not ticks.size
        or ticks.dtype != np.int64
        or ticks.min() < 1
        or ticks.max() > limit
    ):
        raise ValueError("Invalid mel grouping lengths")
    start = 0
    slices = []
    size = 0
    for i, n in enumerate(ticks):
        if size + n > limit:
            slices.append((start, i))
            start = i
            size = 0
        size += int(n)
    return [*slices, (start, len(ticks))]


def pcm_reader(rows, index=INDEX):
    import soundfile as sf
    import soxr

    with np.load(index, allow_pickle=False) as files:
        if not np.array_equal(files["ids"], [json.dumps(r["path"]) for r in rows]):
            raise ValueError("Expected exact prior waveform order")
        hashes = files["hashes"]
        if hashes.shape != (len(rows),):
            raise ValueError("Missing waveform digests")

    def read(i):
        row = rows[i]
        x, sr = sf.read(row["path"], dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != 16000:
            x = soxr.resample(x, sr, 16000).astype(np.float32)
        x = np.ascontiguousarray(x, dtype=np.float32)
        if hashlib.sha256(memoryview(x).cast("B")).hexdigest() != hashes[i]:
            raise ValueError("Full waveform identity changed")
        return x[: TICK * row["n_ticks"]]

    return read


def stream_pack(model, waves, ticks):
    if (
        ticks.ndim != 1
        or not ticks.size
        or ticks.dtype != np.int64
        or ticks.min() < 1
        or ticks.max() > 64
    ):
        raise ValueError("Invalid training block")
    output = np.empty((int(ticks.sum()) * PER_TICK, MELS), np.float16)
    offset = 0
    for pcm, n in zip(waves, ticks, strict=True):
        if not isinstance(pcm, np.ndarray) or pcm.shape != (TICK * n,):
            raise ValueError("Incomplete waveform")
        x, _ = model(pcm)
        finish = offset + PER_TICK * int(n)
        if x.shape != (finish - offset, MELS):
            raise ValueError("Incomplete mel features")
        output[offset:finish] = x
        offset = finish
    return {"ticks": ticks.copy(), "mel": output}
