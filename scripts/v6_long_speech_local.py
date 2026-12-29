from __future__ import annotations

import argparse
import hashlib
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from scripts import v6_long_speech_data as data
from scripts import v6_morgan_capture as legacy
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

HERE = Path("scripts/v6_long_speech_local.py")
TAPS = ("early", "middle", "final")
WIDTHS = {"small": 640, "wide_delta": 640, **dict.fromkeys(TAPS, 1536)}
ROOT = data.ROOT / "local"


def validate(values, n):
    if (
        set(values) != set(WIDTHS)
        or not 0 < n <= data.SIZE
        or any(
            values[k].shape != (n, width)
            or values[k].dtype != np.float32
            or not np.isfinite(values[k]).all()
            for k, width in WIDTHS.items()
        )
    ):
        raise ValueError("Wrong number or width of local comparison views")


def block(path, marker, n, build):
    side = path.with_suffix(".json")
    if path.is_symlink() or side.is_symlink():
        raise ValueError("Linked view block")
    values = legacy.bank.block(path, marker, build)
    if values is not None:
        validate(values, n)
    return values


@torch.inference_mode()
def contextual(context, parts):
    if not 0 < len(parts) <= data.GROUP or any(
        part.ndim != 2
        or part.shape[1] != 512
        or not 0 < len(part) <= data.MAX_TICKS * 4
        or len(part) % 4
        or part.dtype != np.float16
        or not np.isfinite(part).all()
        for part in parts
    ):
        raise ValueError("Expected complete unpadded frame sequences for this group")
    lengths = np.asarray([len(part) for part in parts], dtype=np.int64)
    x = pad_sequence([torch.from_numpy(part).float() for part in parts], batch_first=True)
    prefix = np.r_[0, lengths.cumsum()]
    taps = {k: np.empty((int(prefix[-1]), 768), np.float32) for k in TAPS}
    state = None
    for start in range(0, x.size(1), 4):
        outputs, state = context.step(x[:, start : start + 4], state)
        if state is None:
            raise ValueError("No persistent state for the next acoustic tick")
        active = np.nonzero(start < lengths)[0]
        for name, layer in zip(TAPS, outputs, strict=True):
            if layer.shape != (len(parts), 4, 768) or layer.dtype != torch.float32:
                raise ValueError("Mismatched streaming layer")
            frames = layer.numpy()
            for i in active:
                pos = int(prefix[i]) + start
                taps[name][pos : pos + 4] = frames[i]
    return {k: legacy.bank.src.features.pool(values, lengths) for k, values in taps.items()}


@torch.inference_mode()
def acoustic(waves, anchor, wave):
    ticks = np.asarray([len(w) // data.SAMPLES for w in waves], dtype=np.int64)
    if (
        not 0 < len(waves) <= data.GROUP
        or not 0 < ticks.min() <= ticks.max() <= data.MAX_TICKS
        or any(
            w.shape != (n * data.SAMPLES,) or w.dtype != np.float32 or not np.isfinite(w).all()
            for w, n in zip(waves, ticks, strict=True)
        )
    ):
        raise ValueError("Invalid padded utterances")
    features = np.concatenate([data.vab.continuous_frames(w, 48) for w in waves]).astype(np.float32)
    pooled = legacy.bank.src.reduce_bank(features, ticks, lambda x: anchor.encode(x)[0], 1)
    values = {
        "small": legacy.pool.previous.bank.subspace(pooled, "first"),
        "wide_delta": legacy.pool.previous.bank.subspace(pooled, "last"),
    }
    legacy.pool.previous.checked(pooled, values["small"])
    frames = data.stems(wave.stem, waves)
    parts = np.split(frames, ticks.cumsum()[:-1] * 4)
    values.update(contextual(wave.context, parts))
    validate(values, len(waves))
    return values


def signature():
    data.protocol()
    legacy.pool.protocol()
    if (
        torch.get_num_threads() != 1
        or any(legacy.views.PLAN["widths"][k] != v for k, v in WIDTHS.items())
        or tuple(legacy.views.PLAN["views"]["wide"]) != tuple(WIDTHS)
    ):
        raise ValueError("Unknown listener layout or threading")
    return {
        "program": sha(HERE),
        "plan": sha(data.DESIGN),
        "inputs": sha(data.INPUTS),
        "loader": sha(data.HERE),
        "weights": legacy.views.signature(),
        "sources": {
            Path(f.__file__).name: sha(Path(f.__file__).resolve().relative_to(Path.cwd()))
            for f in (
                legacy.bank.runtime,
                legacy.pool.previous,
                legacy.pool.previous.seal,
                legacy.pool.previous.bank,
                legacy.bank.src.features,
            )
        },
        "threads": 1,
        "widths": WIDTHS,
        "mode": "continuous_causal_ticks_reset_only_for_new_clip",
    }


@torch.inference_mode()
def capture(build, seconds):
    started = time.monotonic()
    stamp = signature()
    prior = committed(data.INPUTS)
    if build and any(path.exists() for path in (data.LOCAL, data.PRED, data.RESULT)):
        raise ValueError("Long utterance views frozen")
    records = data.files()
    hashes = [r["lfs"]["sha256"] for r in records]
    if hashlib.sha256("".join(hashes).encode()).hexdigest() != prior["order"]:
        raise ValueError("Changed utterance order")

    @lru_cache(maxsize=1)
    def models():
        return legacy.pool.previous.seal.load_encoder(
            "wide_delta"
        ).eval(), legacy.bank.runtime.build(True).eval()

    rows = []
    pins = []
    try:
        for j, (_, group) in enumerate(data.partitions(records)):
            start = j * data.GROUP
            end = start + len(group)
            path = ROOT / f"local_{j:03d}.npz"
            samples = prior["samples"][start:end]
            marker = stamp | {"index": j, "samples": samples, "audio": hashes[start:end]}
            arrays = block(path, marker, len(group), build)
            if arrays is None:
                if time.monotonic() - started >= seconds:
                    print("Paused", j, len(rows), flush=True)
                    return None
                waves, lengths = data.load_waveforms(group)
                if lengths != samples:
                    raise ValueError("Changed PCM lengths")
                fresh = acoustic(waves, *models())
                path.parent.mkdir(exist_ok=True, parents=True)
                data.save(path, marker, fresh)
                arrays = block(path, marker, len(group), False)
                if any(not np.array_equal(arrays[k], v) for k, v in fresh.items()):
                    raise ValueError("Lossy local comparison storage")
                print("pooled", end, round(time.monotonic() - started, 2), flush=True)
            rows.append(arrays)
            pins.append(digest(path))
    finally:
        models.cache_clear()
    if signature() != stamp:
        raise ValueError("Local lineage changed during capture")
    merged = {k: np.concatenate([item[k] for item in rows]) for k in WIDTHS}
    validate(merged, data.SIZE)
    return merged, stamp | {
        "order": prior["order"],
        "n": data.SIZE,
        "blocks": pins,
        "ticks": prior["ticks"],
    }


def frozen():
    arrays, record = capture(False, 0)
    if record != committed(data.LOCAL):
        raise ValueError("Changed frozen long utterance comparison")
    return arrays


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["capture", "seal", "verify"])
    parser.add_argument("--seconds", type=int, default=900)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "capture":
        if args.seconds <= 0:
            raise ValueError("Expected a positive time limit")
        if capture(True, args.seconds) is not None:
            print("Complete", data.SIZE)
    elif args.command == "seal":
        _, record = capture(False, 0)
        write_once(data.LOCAL, record)
        print("Sealed", record["n"], digest(data.LOCAL))
    else:
        print("Verified", len(frozen()["small"]), digest(data.LOCAL))
