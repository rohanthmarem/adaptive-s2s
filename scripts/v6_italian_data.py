import argparse
import hashlib
import io
import json
import re
import time
import wave
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.v6_cache import cached, digest, save

EXP = Path("experiments/encoder_v6")
ROOT = Path("out/encoder_v6/emozionalmente")
ZIP = ROOT / "emozionalmente.zip"
PLAN = EXP / "italian_plan.json"
SPEC = json.loads(PLAN.read_bytes())
PREFIX = "emozionalmente/audio/"
BLOCK = 128


def order(z, expected=SPEC["partition"]["recordings"]):
    files = sorted(
        x[len(PREFIX) :] for x in z.namelist() if x.startswith(PREFIX) and x != PREFIX
    )
    if (
        len(files) != expected
        or len(set(files)) != len(files)
        or not all(re.fullmatch(r"[0-9]+[.]wav", x) for x in files)
    ):
        raise ValueError("Unexpected Italian recording inventory")
    return files


def archive():
    if (
        ZIP.stat().st_size != SPEC["source"]["bytes"]
        or digest(ZIP) != SPEC["source"]["hash"]
    ):
        raise ValueError("Unpinned speech archive")
    for file, sha in SPEC["hashes"].items():
        if digest(Path(file)) != sha:
            raise ValueError(f"Input has changed {file}")
    return ZipFile(ZIP)


def key(names):
    return hashlib.sha256(json.dumps(names, separators=(",", ":")).encode()).hexdigest()


def decode(raw):
    with wave.open(io.BytesIO(raw), "rb") as w:
        if not (
            w.getnchannels() == 1
            and w.getsampwidth() == 2
            and w.getframerate() == 16000
            and w.getcomptype() == "NONE"
        ):
            raise ValueError("Expected mono 16 kHz PCM16")
        n = w.getnframes()
        samples = np.frombuffer(w.readframes(n), dtype="<i2")
    if not n or len(samples) != n:
        raise ValueError("Truncated PCM")
    return np.pad(samples.astype(np.float32) / 32768, (0, -n % 1280)), n


def frames(records, extract):
    energy = []
    emitted = []
    ticks = []
    for value in records:
        x, n = decode(value)
        f, _, _ = extract(x)
        if f.shape != (len(x) // 320, 42):
            raise ValueError("Mismatched frame count")
        emitted.append(f)
        ticks.append(len(f) // 4)
        energy.append([n / 16000, np.sqrt(np.mean(x[:n] ** 2, dtype=np.float64))])
    return {
        "energy": np.array(energy),
        "frames": np.concatenate(emitted).astype(np.float32),
        "ticks": np.asarray(ticks, np.int32),
    }


def layout(files):
    common = {
        "plan": digest(PLAN),
        "extract": digest(Path(__file__)),
        "archive": SPEC["source"]["hash"],
        "inventory": key(files),
    }
    for start in range(0, len(files), BLOCK):
        block = files[start : start + BLOCK]
        path = ROOT / "frames" / f"{start:05d}.npz"
        yield path, block, common | {"rows": key(block), "first": start}


def source(files):
    for path, block, meta in layout(files):
        if not cached(path, meta):
            raise ValueError(f"Unverified Italian features {path}")
        yield path, block, meta


def build(seconds):
    started = time.monotonic()
    with archive() as z:
        files = order(z)
        for path, block, meta in layout(files):
            if cached(path, meta):
                continue
            if seconds is not None and time.monotonic() - started >= seconds:
                return
            from adaptive_s2s.causal_prosody import extract_causal_frames

            batch = frames(
                (z.read(PREFIX + name) for name in block), extract_causal_frames
            )
            save(path, meta, batch)
            print(
                path.name,
                len(block),
                batch["ticks"].sum(),
                round(time.monotonic() - started, 1),
                flush=True,
            )
        print("verified", sum(len(b) for _, b, _ in source(files)), key(files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float)
    build(parser.parse_args().seconds)
