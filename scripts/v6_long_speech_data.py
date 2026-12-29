from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from adaptive_s2s.long_speech import GROUP, MAX_TICKS, SAMPLES, SIZE, validate
from scripts import v6_gated_features as bank
from scripts import v6_vab as vab
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

DESIGN = vab.DESIGN.with_name("long_speech_plan.json")
PLAN = json.loads(DESIGN.read_bytes())
SOURCE = PLAN["source"]
ROOT = vab.ROOT.parent / "long_speech"
RAW = vab.ROOT
MANIFEST = vab.MANIFEST
HERE = Path("scripts/v6_long_speech_data.py")
FRAME = Path("src/adaptive_s2s/long_speech.py")
INPUTS = DESIGN.with_name("long_speech_inputs.json")
HIDDEN = DESIGN.with_name("long_speech_hidden.json")
LOCAL = DESIGN.with_name("long_speech_local.json")
PRED = DESIGN.with_name("long_speech_predictions.json")
RESULT = DESIGN.with_name("long_speech_test.json")
LICENSE = RAW / "LICENSE"


def protocol():
    design = committed(DESIGN)
    prior = committed(DESIGN.with_name(SOURCE["prior"]))
    if (
        design != PLAN
        or SOURCE["labels"] != vab.SPEC["classes"]
        or SOURCE["revision"] != vab.SPEC["revision"]
        or prior["revision"] != SOURCE["revision"]
        or prior["manifest"] != SOURCE["manifest"]
        or prior["primary"] != PLAN["models"]["prior"]
        or prior["speaker_ids_available"] is not False
        or SOURCE["n"] != SIZE
        or SOURCE["tick"] != SAMPLES
        or SOURCE["max_ticks"] != MAX_TICKS
        or PLAN["execution"]["block_size"] != GROUP
        or any(sha(Path(p)) != v for p, v in PLAN["pins"].items())
    ):
        raise ValueError("Changed long-form comparison")
    return design


def files():
    if MANIFEST.is_symlink() or digest(MANIFEST) != SOURCE["manifest"]:
        raise ValueError("Unexpected audio inventory")
    items = vab.inventory(json.loads(MANIFEST.read_bytes()))
    if LICENSE.is_symlink() or not vab.matches(items["LICENSE"], LICENSE.read_bytes()):
        raise ValueError("Mismatched recording license")
    ordered = [items[k] for k in sorted(items) if k.startswith("audio/")]
    fingerprints = [row["lfs"]["sha256"] for row in ordered]
    if (
        len(ordered) != SIZE
        or len(set(fingerprints)) != SIZE
        or not all(re.fullmatch(r"[0-9a-f]{64}", v) for v in fingerprints)
    ):
        raise ValueError("Incomplete or repeated long utterance")
    return ordered


def recording(root, record):
    name = record["rfilename"]
    path = root / name
    if (
        not re.fullmatch(r"audio/[A-Za-z0-9_-]+\.wav", name)
        or path.is_symlink()
        or path.parent.is_symlink()
        or path.stat().st_size != record["size"]
        or digest(path) != record["lfs"]["sha256"]
    ):
        raise ValueError("Unrecognized recording or byte mismatch")
    with sf.SoundFile(path) as f:
        if (
            f.samplerate != 16000
            or f.channels != 1
            or not 0 < f.frames <= MAX_TICKS * SAMPLES
            or f.format != "WAV"
        ):
            raise ValueError("Require a complete mono recording at 16 kHz")
        wave = f.read(dtype="float32")
        if len(wave) != f.frames or not np.isfinite(wave).all():
            raise ValueError("Invalid waveform")
    return np.pad(wave, (0, (-len(wave)) % SAMPLES)), len(wave)


def cache(path, marker, lengths, builder=None):
    side = path.with_suffix(".json")
    if path.is_symlink() or side.is_symlink():
        raise ValueError("Cannot follow a cache link")
    fresh = None
    if not path.exists() and not side.exists() and builder is not None:
        fresh = builder()
        validate(fresh, lengths)
        save(path, marker, fresh)
    if not cached(path, marker):
        raise ValueError("Missing or changed stem cache")
    with np.load(path, allow_pickle=False) as z:
        if len(z.files) != 2:
            raise ValueError("Unexpected speech fields")
        validate(z, lengths)
        if fresh is not None and any(not np.array_equal(v, z[k]) for k, v in fresh.items()):
            raise ValueError("Lossy stem capture")
    return digest(path)


def partitions(records):
    if len(records) != SIZE:
        raise ValueError("Expected all clips")
    for start in range(0, SIZE, GROUP):
        index = start // GROUP
        yield f"stems_{index:03d}.npz", records[start : start + GROUP]


def load_waveforms(group):
    rows = [recording(RAW, record) for record in group]
    return [r[0] for r in rows], [r[1] for r in rows]


@torch.inference_mode()
def stems(network, waves):
    frames = []
    for w in waves:
        if (
            w.ndim != 1
            or w.dtype != np.float32
            or len(w) % SAMPLES
            or not 0 < len(w) <= MAX_TICKS * SAMPLES
            or not np.isfinite(w).all()
        ):
            raise ValueError("Expected complete padded long utterances")
        latent = bank.audio.stem_features(network, torch.from_numpy(w)[None])
        if latent.shape != (1, len(w) // 320, 512) or latent.dtype != torch.float32:
            raise ValueError("Unexpected long utterance frame count")
        frames.append(latent[0].cpu().numpy().astype(np.float16))
    return np.concatenate(frames)


@torch.inference_mode()
def capture(build, seconds=None):
    started = time.monotonic()
    protocol()
    if build and any(x.exists() for x in (INPUTS, HIDDEN, LOCAL, PRED, RESULT)):
        raise ValueError("Already sealed")
    cfg = bank.guard()
    records = files()
    spec = {
        "plan": sha(DESIGN),
        "loader": sha(HERE),
        "frames": sha(FRAME),
        "source": cfg["base"]["sha"],
        "license": digest(LICENSE),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    hashes = [x["lfs"]["sha256"] for x in records]

    @lru_cache(maxsize=1)
    def network():
        return bank.proof.stem(bank.proof.pretrained())

    samples = []
    parts = {}
    try:
        for j, (name, group) in enumerate(partitions(records)):
            path = ROOT / "inputs" / name
            if (
                build
                and not path.exists()
                and seconds is not None
                and time.monotonic() - started >= seconds
            ):
                print("Paused", len(samples), flush=True)
                return None
            waves, lengths = load_waveforms(group)
            marker = spec | {
                "index": j,
                "sha": hashes[j * GROUP : (j + 1) * GROUP],
                "samples": lengths,
            }

            def build_part(waves=waves, lengths=lengths):
                frames = stems(network(), waves)
                return {"samples": np.array(lengths, np.int64), "frames": frames}

            parts[name] = cache(path, marker, lengths, build_part if build else None)
            samples.extend(lengths)
            if build:
                print("stem", len(samples), round(time.monotonic() - started, 2), flush=True)
    finally:
        network.cache_clear()
    return spec | {
        "n": len(samples),
        "order": hashlib.sha256("".join(hashes).encode()).hexdigest(),
        "samples": samples,
        "ticks": sum((n + SAMPLES - 1) // SAMPLES for n in samples),
        "packs": parts,
    }


def main(build, seconds):
    result = capture(build, seconds)
    if result is None:
        return
    if build:
        write_once(INPUTS, result)
    elif result != committed(INPUTS):
        raise ValueError("Unmatched long-form inputs")
    print("sealed" if build else "verified", result["n"], result["ticks"], len(result["packs"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--seconds", type=float)
    args = parser.parse_args()
    main(args.build, args.seconds)
