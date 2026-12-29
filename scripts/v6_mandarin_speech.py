from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import time
from dataclasses import replace
from itertools import islice
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from adaptive_s2s import transfer_speech
from scripts import v6_deep_voice_pool as deep
from scripts import v6_language_features as language
from scripts import v6_long_speech_gpu as layers
from scripts import v6_long_speech_local as local
from scripts import v6_mcae as data
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

PLAN = data.PLAN.with_name("mandarin_speech_plan.json")
SPEC = json.loads(PLAN.read_bytes())
ROOT = data.ROOT / "speech"
FEATURES = PLAN.with_name("mandarin_speech_features.json")
PRED = PLAN.with_name("mandarin_speech_predictions.json")
RESULT = PLAN.with_name("mandarin_speech_test.json")
HERE = Path("scripts/v6_mandarin_speech.py")
BRANCHES = ("stem", "old", "raw", "adapted")
legacy = local.legacy
audio = deep.prior.audio


def metadata():
    meta = SPEC["dataset"]
    if (
        committed(PLAN) != SPEC
        or sha(data.PLAN) != meta["snapshot"]
        or data.PUB["order"] != meta["labels"]
        or data.PUB["validated"] != meta["included"]
        or torch.get_num_threads() != 1
        or any(sha(Path(k)) != v for k, v in SPEC["pins"].items())
    ):
        raise ValueError("Changed Mandarin trial")
    deep.protocol()
    proof = deep.check.accepted()
    source = committed(data.INPUTS)
    if (
        source["grid"]["actor"] != meta["actor"]
        or source["ticks"] != meta["total_ticks"]
        or source["grid"]["sentences"] != meta["sentences"]
        or source["formats"] != {"(48000, 1, 'PCM_16')": meta["included"]}
    ):
        raise ValueError("Changed Mandarin input panel")
    files = (
        PLAN,
        HERE,
        Path("src/adaptive_s2s/transfer_speech.py"),
        deep.SPEC,
        Path("scripts/v6_deep_voice_pool.py"),
        Path("scripts/v6_chunk_features.py"),
        deep.job.FIT,
        deep.check.CHECK,
    )
    return {
        "hashes": {str(p): sha(p) for p in files},
        "weights": legacy.views.signature(),
        "prefix": proof["prefix"],
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }


def waveform(raw, features, ticks):
    try:
        with sf.SoundFile(io.BytesIO(raw)) as f:
            if (
                (f.samplerate, f.channels, f.subtype) != (48000, 1, "PCM_16")
                or f.format not in ("WAV", "WAVEX")
                or len(f) > 48000 * 30
            ):
                raise ValueError("Incompatible Mandarin audio")
            x = language.normalize(f.read(dtype="float32"), f.samplerate)
    except sf.LibsndfileError as error:
        raise ValueError("Damaged Mandarin audio") from error
    if ticks <= 0 or ticks != len(x) // 1280 or features.dtype != np.float32:
        raise ValueError("Recording length or prior feature type changed")
    wave = x[: ticks * 1280]
    if not np.array_equal(legacy.extract_causal_frames(wave)[0], features):
        raise ValueError("Earlier speech frames and recording disagree")
    return wave


def recordings():
    for name, stamp in data.files(False).items():
        path = data.check_file(data.ROOT / name, stamp)
        yield from data.members(path, path.stem)


def aligned(records, names, blocks):
    offset = 0
    if not names or len(set(names)) != len(names):
        raise ValueError("Missing or duplicate recording")
    for block in blocks:
        n = block["n"]
        batch = list(islice(records, n))
        if not n or len(batch) != n or [k for k, _ in batch] != names[offset : offset + n]:
            raise ValueError("Wrong recording order or count")
        source = hashlib.sha256()
        for name, raw in batch:
            source.update(json.dumps(name).encode("utf8"))
            source.update(hashlib.sha256(raw).digest())
        if source.hexdigest() != block["source"]:
            raise ValueError("Changed input bytes")
        yield batch
        offset += n
    if offset != len(names) or next(records, None) is not None:
        raise ValueError("Incomplete recording inventory")


def widths(tag):
    if tag == "old":
        return local.WIDTHS
    if tag not in layers.KEYS:
        raise ValueError("Unknown speech bank")
    return dict.fromkeys(layers.KEYS[tag], 2048)


def validate(tag, ticks, values):
    if tag == "stem":
        if set(values) != {"stem"}:
            raise ValueError("Unexpected stem block")
        audio.sequences(values["stem"], ticks)
    else:
        transfer_speech.validate_bank(values, widths(tag), len(ticks))


def open_block(path, marker, tag, ticks, build):
    if path.is_symlink() or path.with_suffix(".json").is_symlink() or path.parent.is_symlink():
        raise ValueError("Linked study cache")
    values = audio.block(path, marker, build)
    if values is not None:
        validate(tag, ticks, values)
    return values


def store(path, marker, tag, ticks, values):
    validate(tag, ticks, values)
    if open_block(path, marker, tag, ticks, True) is not None:
        raise ValueError("Previously captured")
    save(path, marker, values)
    check = open_block(path, marker, tag, ticks, False)
    if any(not np.array_equal(check[k], v) for k, v in values.items()):
        raise ValueError("Lossy speech cache")


def model_for(tag):
    if tag == "old":
        return (
            legacy.pool.previous.seal.load_encoder("wide_delta").eval(),
            legacy.bank.runtime.build(True).eval(),
        )
    if tag == "raw":
        raw_shape = replace(layers.SHAPE, taps=layers.TAPS["raw"])
        teacher = deep.wave.GatedContext.from_ssl(deep.check.proof.pretrained(), raw_shape)
        return deep.prior.raw_context(teacher)
    if tag == "stem":
        return deep.check.proof.stem(deep.check.proof.pretrained())
    if tag != "adapted":
        raise ValueError("Unregistered model")
    job = deep.job
    parent = job.data.prior.frozen()
    if digest(parent) != deep.check.accepted()["prefix"]:
        raise ValueError("Unexpected prefix weights")
    teacher = deep.wave.GatedContext.from_ssl(deep.check.proof.pretrained(), layers.SHAPE)
    prefix = torch.load(parent, map_location="cpu", weights_only=True)
    update = torch.load(job.frozen() / "pair.pt", map_location="cpu", weights_only=True)
    net = deep.deep.extend(teacher, prefix, 16)
    del teacher, prefix
    deep.wave.load_adaptation(net, update)
    return deep.wave.merge(net)


def anchors(record, waves, models):
    anchor, wave = models
    ticks = record["ticks"]
    rows = legacy.bank.src.reduce_bank(record["frames"], ticks, lambda x: anchor.encode(x)[0])
    compact = legacy.pool.previous.bank.subspace(rows, "first")
    legacy.pool.previous.checked(rows, compact)
    y = legacy.bank.convolve(waves, ticks, wave.stem, "cpu")
    return {
        "small": compact,
        "wide_delta": legacy.pool.previous.bank.subspace(rows, "last"),
        **legacy.layers(wave.context, y, ticks),
    }


def encode(tag, model, record, batch, stem):
    ticks = record["ticks"]
    if tag in ("old", "stem"):
        parts = np.split(record["frames"], ticks.cumsum()[:-1] * 4)
        waves = [
            waveform(raw, x, int(n)) for (_, raw), x, n in zip(batch, parts, ticks, strict=True)
        ]
        if tag == "old":
            return anchors(record, waves, model)
        return {"stem": audio.convolve(waves, ticks, model, "cpu", deep.prior.LIMITS["batch"])}
    if tuple(model.shape.taps) != layers.TAPS[tag]:
        raise ValueError("Wrong acoustic layer selection")
    return transfer_speech.acoustic_moments(
        model,
        audio.sequences(stem, ticks),
        deep.prior.batches(ticks),
        layers.KEYS[tag],
        ("pair24",) if tag == "adapted" else (),
    )


def location(tag, j):
    return ROOT / tag / f"part_{j:03d}.npz"


@torch.inference_mode()
def branch(tag, stamp, names, blocks, build, deadline, merge):
    raw = build and tag in ("stem", "old")
    samples = aligned(recordings(), names, blocks) if raw else (None for _ in blocks)
    net = None
    hashes = []
    buffers = {k: [] for k in widths(tag)} if merge and tag != "stem" else {}
    for j, (block, batch) in enumerate(zip(blocks, samples, strict=True)):
        path = location(tag, j)
        record = data.bank(block)
        ticks = record["ticks"]
        inputs = {"metadata": stamp, "part": j, "record": block}
        marker = inputs | {"branch": tag}
        stem = None
        if tag in layers.TAPS:
            source = location("stem", j)
            stem = open_block(source, inputs | {"branch": "stem"}, "stem", ticks, False)["stem"]
            marker["stem"] = digest(source)
        arrays = open_block(path, marker, tag, ticks, build)
        if arrays is None:
            if time.monotonic() >= deadline:
                print("Paused", tag, j, flush=True)
                return None
            if net is None:
                net = model_for(tag)
            arrays = encode(tag, net, record, batch, stem)
            store(path, marker, tag, ticks, arrays)
            print(tag, j + 1, len(blocks), flush=True)
        hashes.append(digest(path))
        for key, bucket in buffers.items():
            bucket.append(arrays[key])
    return {k: np.concatenate(v) for k, v in buffers.items()}, hashes


def collect(tag, seconds, merge=False):
    if tag not in (*BRANCHES, "all") or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid branch or duration")
    deadline = time.monotonic() + seconds
    build = tag != "all"
    if build and any(path.exists() for path in (FEATURES, PRED, RESULT)):
        raise ValueError("Refusing changes after capture")
    stamp = metadata()
    names, blocks = data.manifest()
    parts = {}
    values = {}
    for key in (tag,) if build else BRANCHES:
        result = branch(key, stamp, names, blocks, build, deadline, merge)
        if result is None:
            return None
        arrays, parts[key] = result
        if arrays.keys() & values.keys() or len(parts[key]) != len(blocks):
            raise ValueError("Duplicate taps or incomplete blocks")
        values.update(arrays)
    if metadata() != stamp or (names, blocks) != data.manifest():
        raise ValueError("Acoustic sources changed")
    return values, {"inputs": stamp, "count": len(names), "blocks": parts}


def run(command, seconds):
    if command in BRANCHES:
        if collect(command, seconds) is not None:
            print("Complete", command)
        return
    if command not in ("seal", "verify"):
        raise ValueError("Unknown capture mode")
    _, proof = collect("all", seconds)
    if command == "seal":
        write_once(FEATURES, proof)
    elif proof != committed(FEATURES):
        raise ValueError("Changed Mandarin evidence")
    print(command, proof["count"], digest(FEATURES))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=[*BRANCHES, "seal", "verify"])
    parser.add_argument("--seconds", type=float, default=300)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.command, args.seconds)
