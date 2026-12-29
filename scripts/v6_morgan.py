from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import wave
import zipfile
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.signal import firwin, resample_poly

from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

PLAN = Path("experiments/encoder_v6/morgan_plan.json")
SPEC = json.loads(PLAN.read_bytes())
MANIFEST = PLAN.with_name("morgan_inputs.json")
PRED = PLAN.with_name("morgan_predictions.json")
RESULT = PLAN.with_name("morgan_test.json")
ROOT = Path("out/encoder_v6/morgan")
ARCHIVE = ROOT / "mess.zip"
SOURCE = Path("scripts/v6_morgan.py")
CHUNK = 64
N = 1800


def protocol():
    values = committed(PLAN)
    if (
        values != SPEC
        or SPEC["source"]["expected"]
        != {"clips": N, "emotions": 4, "talkers": 6, "cue_names": 3, "per_cell": 25}
        or list(SPEC["labels"].items()) != [("angry", 0), ("happy", 3), ("sad", 5), ("calm", 6)]
        or SPEC["clip"]["max_history"] != 8
        or len(set(SPEC["clip"]["seeds"])) != 8
        or SPEC["training"]
        or SPEC["fit_on_target"]
    ):
        raise ValueError("Unexpected transfer protocol")
    return values


def provenance():
    pins = protocol()["pins"]
    current = {name: digest(PLAN.with_name(name)) for name in pins}
    if current != pins or len(pins) != 6:
        raise ValueError("Changed listener heads or development selection")
    return current


class Take(NamedTuple):
    actor: int
    cue: int
    label: int
    ordinal: int


def identify(name):
    match = re.fullmatch(r"([AHSC])([FM])([123])([MTV])([0123]\d)_SCR\.wav", name)
    if not match:
        raise ValueError("Unexpected Morgan audio name")
    style, gender, speaker, cue, num = match.groups()
    if not 1 <= int(num) <= 30:
        raise ValueError("Sentence outside recording inventory")
    return Take(
        "FM".index(gender) * 3 + int(speaker) - 1, "MTV".index(cue), "AHSC".index(style), int(num)
    )


def balanced(entries):
    expected = Counter(dict.fromkeys(product(range(6), range(3), range(4)), 25))
    if (
        len(entries) != N
        or len(set(entries)) != N
        or Counter(t[:3] for t in entries) != expected
        or any(not 1 <= t.ordinal <= 30 for t in entries)
    ):
        raise ValueError("Missing, repeated, or unbalanced recording")


def names(z):
    rows = [
        n
        for n in z.namelist()
        if n.lower().endswith(".wav")
        and not n.startswith("__MACOSX/")
        and not Path(n).name.startswith(".")
    ]
    if not rows or len(set(rows)) != len(rows):
        raise ValueError("Duplicate or missing archive entry")
    for n in rows:
        identify(n)
        if z.getinfo(n).file_size > 4 * 1024**2:
            raise ValueError("Unexpectedly large recording")
    return rows


def pcm(raw):
    try:
        with wave.open(io.BytesIO(raw)) as stream:
            n = stream.getnframes()
            rate = stream.getframerate()
            if (stream.getnchannels(), stream.getsampwidth(), stream.getcomptype()) != (
                1,
                2,
                "NONE",
            ) or not 8000 <= rate <= 96000:
                raise ValueError("Expected uncompressed mono PCM16")
            content = stream.readframes(n)
    except (wave.Error, EOFError) as exc:
        raise ValueError("Bad audio header") from exc
    if (
        len(content) != n * 2
        or n * 16000 < rate * 1280
        or not np.any(np.frombuffer(content, dtype="<i2"))
    ):
        raise ValueError("Truncated or empty utterance")
    return rate, content


def key(raw):
    return hashlib.sha256(pcm(raw)[1]).hexdigest()


@lru_cache(maxsize=8)
def coefficients(width):
    return firwin(20 * width + 1, 1 / width, window=("kaiser", 5.0)).astype(np.float32)


def audio(raw):
    rate, buf = pcm(raw)
    x = np.frombuffer(buf, dtype="<i2").astype(np.float32) / 32768
    if rate != 16000:
        common = math.gcd(rate, 16000)
        up, down = 16000 // common, rate // common
        x = resample_poly(x, up, down, window=coefficients(max(up, down)))
    result = np.ascontiguousarray(x[: len(x) // 1280 * 1280])
    if not len(result) or result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError("Corrupt 16 kHz signal")
    return result


def index(z):
    table = {}
    for name in names(z):
        raw = z.read(name)
        uid = key(raw)
        if uid in table:
            raise ValueError("Duplicate sample bytes")
        table[uid] = name
    balanced([identify(n) for n in table.values()])
    return dict(sorted(table.items()))


def timeline(speakers):
    if (
        speakers.shape != (N,)
        or speakers.dtype.kind not in "iu"
        or not np.array_equal(np.sort(speakers), np.repeat(np.arange(6), 300))
    ):
        raise ValueError("Expected six complete actor panels")
    own = np.full((8, N, 8), -1, np.int32)
    other = np.full_like(own, -1)
    rounds = np.full((8, N), -1, np.int32)
    for d, seed in enumerate(SPEC["clip"]["seeds"]):
        rng = np.random.Generator(np.random.PCG64(seed))
        order = np.stack([rng.permutation(np.flatnonzero(speakers == a)) for a in range(6)])
        alternate = np.roll(order, int(rng.integers(1, 6)), axis=0)
        for r, ids in enumerate(order.T):
            start = max(0, r - 8)
            own[d, ids, : r - start] = order[:, start:r]
            other[d, ids, : r - start] = alternate[:, start:r]
            rounds[d, ids] = r
    return {"actors": speakers, "rounds": rounds, "self": own, "foreign": other}


def inventory():
    source = SPEC["source"]
    if (
        ARCHIVE.is_symlink()
        or ARCHIVE.stat().st_size != source["size"]
        or digest(ARCHIVE, "md5") != source["md5"]
    ):
        raise ValueError("Unrecognized Morgan release")
    with zipfile.ZipFile(ARCHIVE) as z:
        for name, expected in source["supplements"].items():
            if hashlib.md5(z.read(name)).hexdigest() != expected:
                raise ValueError("Incomplete Morgan supplement")
        table = index(z)
    return table


def schedule(table):
    return timeline(np.asarray([identify(n).actor for n in table.values()], np.int32))


def fingerprint(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def identity(table):
    return {
        "plan": digest(PLAN),
        "reader": digest(SOURCE),
        "archive": digest(ARCHIVE),
        "prior": provenance(),
        "order": hashlib.sha256("".join(table).encode()).hexdigest(),
        "history": {k: fingerprint(v) for k, v in schedule(table).items()},
    }


def block(positions, meta, number, build):
    start = number * CHUNK
    sub = positions[start : start + CHUNK]
    if not sub:
        raise ValueError("Missing audio block")
    path = ROOT / "signals" / f"{number:03d}.npz"
    stamp = meta | {"chunk": number}
    if build and not path.exists() and not path.with_suffix(".json").exists():
        if MANIFEST.exists() or PRED.exists():
            raise ValueError("Signals already sealed")
        with zipfile.ZipFile(ARCHIVE) as z:
            signals = [audio(z.read(n)) for n in sub]
        ticks = np.array([len(x) // 1280 for x in signals], np.int32)
        save(path, stamp, {"audio": np.concatenate(signals), "ticks": ticks})
    if not cached(path, stamp) or path.is_symlink():
        raise ValueError("Missing or changed Morgan recordings")
    with np.load(path, allow_pickle=False) as data:
        x, ticks = data["audio"], data["ticks"]
        if (
            set(data) != {"audio", "ticks"}
            or len(sub) != len(ticks)
            or ticks.ndim != 1
            or ticks.dtype != np.int32
            or not 0 < ticks.min() <= ticks.max() <= 512
            or x.dtype != np.float32
            or x.shape != (ticks.sum() * 1280,)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Changed Morgan audio boundaries")
    return np.split(x, ticks.cumsum()[:-1] * 1280), ticks, digest(path)


def packet(build=False):
    table = inventory()
    positions = list(table.values())
    meta = identity(table)
    hashes = []
    counts = []
    for number in range(math.ceil(N / CHUNK)):
        waves, ticks, sha = block(positions, meta, number, build)
        hashes.extend(fingerprint(x) for x in waves)
        counts.append({"n": len(waves), "sha": sha, "ticks": int(ticks.sum())})
    if len(set(hashes)) != N or identity(table) != meta:
        raise ValueError("Duplicate resampled recording or changed inputs")
    return {
        "inputs": meta,
        "blocks": counts,
        "rows": len(hashes),
        "ticks": sum(c["ticks"] for c in counts),
        "supplement_matches": 6,
    }


def main(build):
    manifest = packet(build)
    if build:
        write_once(MANIFEST, manifest)
    elif manifest != committed(MANIFEST):
        raise ValueError("Different source inventory")
    print(manifest["rows"], manifest["ticks"], manifest["supplement_matches"], digest(MANIFEST))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    main(not cli.parse_args().verify)
