import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s import prominence
from adaptive_s2s.affect_runtime import load_model
from scripts import v6_language_features as bank
from scripts import v6_libri_features as dataset
from scripts.v6_cache import cached, digest, save
from scripts.v6_prosem import committed, write_json

PLAN = Path("experiments/encoder_v6/prominence_plan.json")
LOCK = PLAN.with_name("prominence_features.json")
SPEC = json.loads(PLAN.read_bytes())
ROOT = Path(SPEC["root"])
ARMS = ("raw", *SPEC["arms"])


def timings(stems, table):
    return [[(a, b) for _, a, b in table[s]["words"]] for s in stems]


def validate(frames, lengths, spans):
    if (
        lengths.dtype.kind not in "iu"
        or lengths.shape != (len(spans),)
        or not len(spans)
        or np.any(lengths <= 0)
        or np.any(lengths % 4)
        or frames.shape != (lengths.sum(), 42)
        or not np.isfinite(frames).all()
        or not all(len(s) for s in spans)
    ):
        raise ValueError("Unexpected reader frames or times")


def baseline(frames, lengths, spans):
    validate(frames, lengths, spans)
    clips = np.split(frames, np.cumsum(lengths)[:-1])
    values = [prominence.measure_words(t, x) for t, x in zip(spans, clips, strict=True)]
    return {
        "clock": np.concatenate([a for a, b in values]),
        "signal": np.concatenate([b for a, b in values]),
        "words": np.array(list(map(len, spans)), dtype=np.int32),
    }


@torch.inference_mode()
def encode(model, taps, frames, lengths, spans, batch):
    validate(frames, lengths, spans)
    if batch < 1:
        raise ValueError("Expected positive batch size")
    turns = torch.as_tensor(frames, dtype=torch.float32).split(lengths.tolist())
    order = np.argsort(lengths, kind="stable")
    blocks = [None] * len(turns)
    for start in range(0, len(turns), batch):
        group = order[start : start + batch]
        x = torch.nn.utils.rnn.pad_sequence([turns[i] for i in group], batch_first=True)
        output = prominence.capture_layers(model, x, taps).numpy()
        for i, h in zip(group, output, strict=True):
            blocks[i] = prominence.pool_layers(spans[i], h[: lengths[i] // 4])
    return np.concatenate(blocks)


def source():
    pins = {k: committed(Path(k)) for k in SPEC["fixed"]}
    if pins != SPEC["fixed"]:
        raise ValueError("Frozen source changed")
    doc = json.loads(PLAN.with_name("libri.json").read_bytes())
    table, _, meta = dataset.inventory()
    groups = dataset.group(table)
    if (
        meta != doc["metadata"]
        or set(groups) != set(doc["versions"]["raw"]["features"])
        or len(groups) != SPEC["features"]["readers"]
        or len(table) != SPEC["features"]["turns"]
        or sum(len(item["words"]) for item in table.values()) != SPEC["features"]["words"]
    ):
        raise ValueError("Prominence corpus changed")
    identity = {
        "plan": committed(PLAN),
        "reader": committed(Path("scripts/v6_prominence_cache.py")),
        "pool": committed(Path("src/adaptive_s2s/prominence.py")),
    }
    return table, groups, doc["versions"]["raw"]["features"], identity


def frame_file(reader):
    return dataset.FEATURES / "raw" / (reader + ".npz")


def encoder(name):
    spec = SPEC["arms"][name]
    path = bank.checkpoint(name)
    if digest(path) != spec["hash"]:
        raise ValueError("Encoder identity changed")
    model = load_model(torch.load(path, map_location="cpu", weights_only=True))
    if (
        model.cfg.width != spec["width"]
        or len(model.layers) != spec["taps"][-1]
        or sum(p.numel() for p in model.parameters()) != spec["parameters"]
    ):
        raise ValueError("Unexpected encoder shape")
    return model


def output(name, reader):
    return ROOT / "features" / name / (reader + ".npz")


def inventory(name, info):
    table, groups, pins, identity = info
    if name not in ARMS:
        raise ValueError("Unknown arm")
    for reader, stems in groups.items():
        if digest(frame_file(reader)) != pins[reader]:
            raise ValueError("Frozen frame archive changed")
        stamp = identity | {"arm": name, "reader_id": reader, "input": pins[reader]}
        yield reader, timings(stems, table), stamp


def run(name, seconds):
    start = time.monotonic()
    torch.set_num_threads(1)
    info = source()
    model = None
    for reader, spans, meta in inventory(name, info):
        path = output(name, reader)
        if cached(path, meta):
            continue
        if path.exists() or path.with_suffix(".json").exists():
            raise ValueError("Refusing to replace an incompatible feature cache")
        if time.monotonic() - start >= seconds:
            return
        with np.load(frame_file(reader)) as file:
            x, lengths = file["frames"], file["lengths"]
        if name == "raw":
            data = baseline(x, lengths, spans)
        else:
            if model is None:
                model = encoder(name)
            taps = SPEC["arms"][name]["taps"]
            data = {
                "taps": encode(model, taps, x, lengths, spans, SPEC["features"]["batch"]).astype(
                    np.float16
                )
            }
        save(path, meta, data)
        print(name, reader, sum(map(len, spans)), round(time.monotonic() - start, 2), flush=True)


def freeze():
    info = source()
    record = {"source": info[-1], "arms": {}, "counts": {}}
    ticks = 0
    for name in ARMS:
        rows = {}
        for reader, spans, meta in inventory(name, info):
            p = output(name, reader)
            if not cached(p, meta):
                raise ValueError("Missing feature block")
            n = sum(map(len, spans))
            with np.load(p) as blob:
                if name == "raw":
                    if (
                        set(blob.files) != {"clock", "words", "signal"}
                        or blob["clock"].shape != (n, 4)
                        or blob["signal"].shape != (n, 210)
                        or not np.array_equal(blob["words"], list(map(len, spans)))
                    ):
                        raise ValueError("Invalid baseline block")
                    c = blob["clock"]
                    with np.load(frame_file(reader)) as src:
                        ticks += int(src["lengths"].sum() // 4)
                    record["counts"][reader] = {
                        "turns": len(spans),
                        "words": n,
                        "short_tail": int((c[:, 2] < 1 - 1e-6).sum()),
                        "delayed_partial": int((c[:, 3] < 1 - 1e-6).sum()),
                        "delayed_missing": int((c[:, 3] == 0).sum()),
                    }
                elif (
                    set(blob.files) != {"taps"}
                    or blob["taps"].shape != (n, 2, 3, SPEC["arms"][name]["width"])
                    or blob["taps"].dtype != np.float16
                ):
                    raise ValueError("Invalid encoder features")
                if not all(np.isfinite(blob[k]).all() for k in blob.files):
                    raise ValueError("Nonfinite cache")
            rows[reader] = digest(p)
        record["arms"][name] = rows
    if ticks != SPEC["features"]["ticks"]:
        raise ValueError("Changed tick count")
    write_json(LOCK, record | {"ticks": ticks})
    print(digest(LOCK))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=[*ARMS, "freeze"])
    cli.add_argument("--seconds", type=float, default=180)
    args = cli.parse_args()
    if args.arm == "freeze":
        freeze()
    else:
        run(args.arm, args.seconds)
