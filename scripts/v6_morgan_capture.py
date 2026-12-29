from __future__ import annotations

import argparse
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from adaptive_s2s.causal_prosody import AFFECT_LABELS, extract_causal_frames
from scripts import v6_morgan as data
from scripts import v6_speaker_stream as stream
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

views = stream.views
pool = stream.pool
bank = views.bank
CONTROL_SPEC = data.SPEC["models"]
CONTROLS = tuple(CONTROL_SPEC["controls"])
INNOVATION = ("wide_delta", "continued_delta")
HERE = Path("scripts/v6_morgan_capture.py")


def model_names():
    res = [f"mv_{k}" for k in views.PLAN["views"]] + CONTROL_SPEC["historical_heads"]
    if (
        res != CONTROL_SPEC["names"]
        or tuple(views.CFG["names"]) != CONTROLS
        or len(views.SEEDS) != 3
        or target_classes() != list(data.SPEC["labels"])
        or views.ref.HISTORY != data.SPEC["clip"]["max_history"]
    ):
        raise ValueError("Wrong architecture, classes or prediction axes")
    return res


def target_classes():
    return [AFFECT_LABELS[i] for i in data.SPEC["labels"].values()]


def validate(arrays, n):
    if set(arrays) != set(views.PLAN["widths"]) or n < 1:
        raise ValueError("Missing or additional Morgan views")
    for k, width in views.PLAN["widths"].items():
        v = arrays[k]
        if v.shape != (n, width) or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError("Invalid feature shape or dtype")


def joined(arrays, arm):
    if arm not in INNOVATION:
        raise ValueError("Not an innovation branch")
    return pool.previous.bank.join(arrays["small"], arrays[arm])


def arrange(logits, names, n):
    if (
        len(set(names)) != len(names)
        or not set(CONTROLS).issubset(names)
        or logits.shape != (3, len(names), 8, n, 8)
        or logits.dtype != np.float32
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Different seed, history or model outputs")
    return np.stack([logits[:, names.index(k)] for k in CONTROLS], axis=1)


def layers(encoder, frames, ticks):
    pieces = bank.sequences(frames, ticks)
    names = (*pool.LAYERS, "final")
    values = {k: np.empty((len(ticks), 1536), np.float32) for k in names}
    for ids in bank.ordered(ticks, bank.BATCH):
        x = pad_sequence(
            [torch.from_numpy(pieces[i].astype(np.float32)) for i in ids], batch_first=True
        )
        n = bank.valid_ticks(ticks[ids]) * 4
        length = torch.from_numpy(n)
        mask = torch.arange(x.size(1))[None, :] < length[:, None]
        for name, tap in zip(names, encoder(x, length), strict=True):
            if (
                tap.shape != (*x.shape[:2], 768)
                or tap.dtype != torch.float32
                or not torch.isfinite(tap).all()
            ):
                raise ValueError("Changed layer topology")
            values[name][ids] = bank.src.features.pool(tap[mask].numpy(), n)
    return values


def signature():
    pool.protocol()
    model_names()
    return {
        "program": pool.sha(HERE),
        "inventory": pool.sha(data.MANIFEST),
        "study": pool.sha(data.PLAN),
        "reader": pool.sha(data.SOURCE),
        "bases": views.signature(),
        "code": {
            Path(m.__file__).name: pool.sha(Path(m.__file__))
            for m in (
                stream,
                bank,
                bank.runtime,
                pool.previous,
                pool.previous.seal,
                pool.previous.bank,
                pool.previous.ref,
            )
        },
        "features": pool.sha(Path("src/adaptive_s2s/causal_prosody.py")),
        "threads": torch.get_num_threads(),
    }


def front_end(waves, ticks, models):
    frames = np.concatenate([extract_causal_frames(x)[0] for x in waves]).astype(np.float32)
    output = {}
    for arm in INNOVATION:
        encode = models[arm].encode
        rows = bank.src.reduce_bank(frames, ticks, lambda x, fn=encode: fn(x)[0])
        if "small" not in output:
            output["small"] = pool.previous.bank.subspace(rows, "first")
        pool.previous.checked(rows, output["small"])
        output[arm] = pool.previous.bank.subspace(rows, "last")
    wave = models["speech"]
    stem = bank.convolve(waves, ticks, wave.stem, "cpu")
    return output | layers(wave.context, stem, ticks)


def seal_inputs():
    table = data.inventory()
    frozen = committed(data.MANIFEST)
    stamp = signature()
    if (
        stamp["threads"] != 1
        or frozen["inputs"] != data.identity(table)
        or len(table) != frozen["rows"]
        or len(frozen["blocks"]) != (len(table) + data.CHUNK - 1) // data.CHUNK
    ):
        raise ValueError("Changed recording manifest or runtime")
    return table, frozen, stamp


@torch.inference_mode()
def features(build=False, seconds=None):
    start = time.monotonic()
    if build and (data.PRED.exists() or seconds is None or seconds < 1):
        raise ValueError("Feature extraction requires an open run and a time budget")
    table, frozen, stamp = seal_inputs()
    positions = list(table.values())

    @lru_cache(maxsize=1)
    def models():
        out = {name: pool.previous.seal.load_encoder(name).eval() for name in INNOVATION}
        out["speech"] = bank.runtime.build(True).eval()
        return out

    arrays = []
    hashes = []
    for j, row in enumerate(frozen["blocks"]):
        path = data.ROOT / "features" / f"{j:03d}.npz"
        meta = stamp | {"block": j, "source": row}
        item = bank.block(path, meta, build)
        if item is None:
            if time.monotonic() - start >= seconds:
                print("paused", j, len(frozen["blocks"]), flush=True)
                return None
            waves, ticks, sha = data.block(positions, frozen["inputs"], j, False)
            if sha != row["sha"] or int(ticks.sum()) != row["ticks"]:
                raise ValueError("Audio source changed")
            values = front_end(waves, ticks, models())
            validate(values, row["n"])
            save(path, meta, values)
            item = bank.block(path, meta, False)
            print(j + 1, len(frozen["blocks"]), round(time.monotonic() - start, 2), flush=True)
        validate(item, row["n"])
        arrays.append(item)
        hashes.append(digest(path))
    models.cache_clear()
    if signature() != stamp:
        raise ValueError("Source changed during feature collection")
    merged = {k: np.concatenate([row[k] for row in arrays]) for k in views.PLAN["widths"]}
    validate(merged, len(table))
    return merged, data.schedule(table), stamp | {"blocks": hashes}


def trials(arrays, part):
    fit = committed(pool.FIT)
    meta = fit["metadata"]
    if meta != views.signature() | {"projection": meta["projection"]}:
        raise ValueError("Different feature projections")
    bases = {
        k: stream.basis(pool.ROOT / "basis" / f"{k}.npz", meta["projection"][k]) for k in arrays
    }
    for power, value in enumerate(views.CFG["exponents"]):
        selected = [(k, v) for k, v in fit["models"].items() if v["selected"] == power]
        if not selected:
            continue
        projected = views.transform(arrays, bases, value)
        for arm, record in selected:
            result = views.predict(arm, projected, part, record, meta)
            yield f"mv_{arm}", arrange(result, CONTROLS, data.N)
    previous = pool.previous
    small = "guided_medium232"
    old = committed(bank.src.FIT)[small]
    ref = previous.ref.compute(arrays["small"], part, small, old)
    yield small, arrange(ref, previous.ref.CONDITIONS, data.N)
    wide = "wide_delta"
    prior = committed(previous.FIT)[wide]
    alt = previous.predict(wide, joined(arrays, wide), part, prior)
    yield wide, arrange(alt, previous.ref.CONDITIONS, data.N)


def predictions_path(name):
    if name not in model_names():
        raise ValueError("Unknown transfer model")
    return data.ROOT / "predictions" / f"{name}.npz"


def read(name, stamp, expected=None):
    path = predictions_path(name)
    if path.is_symlink() or (expected is not None and digest(path) != expected):
        raise ValueError("Prediction checksum changed")
    row = bank.block(path, stamp | {"model": name}, False)
    if set(row) != {"logits"}:
        raise ValueError("Different prediction inputs")
    return arrange(row["logits"], CONTROLS, data.N)


@torch.inference_mode()
def predict(build):
    if build and data.PRED.exists():
        raise ValueError("Predictions already sealed")
    arrays, part, stamp = features()
    hashes = {}
    for name, x in trials(arrays, part):
        path = predictions_path(name)
        if build and not path.exists() and not path.with_suffix(".json").exists():
            save(path, stamp | {"model": name}, {"logits": x})
        if name in hashes or not np.array_equal(read(name, stamp), x):
            raise ValueError("Unreproducible predictions")
        hashes[name] = digest(path)
    if set(hashes) != set(model_names()) or signature() != stamp_without_blocks(stamp):
        raise ValueError("Prediction inventory changed")
    return {"inputs": stamp, "arrays": hashes, "shape": [3, len(CONTROLS), 8, data.N, 8]}


def stamp_without_blocks(stamp):
    return {k: v for k, v in stamp.items() if k != "blocks"}


def main(command, seconds):
    if command == "extract":
        value = features(True, seconds)
        if value is not None:
            print("complete", len(value[0]), len(value[1]["actors"]))
        return
    if command == "capture":
        write_once(data.PRED, predict(True))
    elif predict(False) != committed(data.PRED):
        raise ValueError("Different frozen inference")
    print(len(model_names()), digest(data.PRED))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=("extract", "capture", "verify"))
    cli.add_argument("--seconds", type=int, default=600)
    args = cli.parse_args()
    main(args.command, args.seconds)
