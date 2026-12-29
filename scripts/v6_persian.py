from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from contextlib import ExitStack
from itertools import compress
from pathlib import Path, PurePosixPath
from typing import NamedTuple

import numpy as np
import soundfile as sf

from adaptive_s2s.causal_prosody import extract_causal_frames
from scripts import v6_listener_mix_subset as subset
from scripts import v6_listener_mix_transfer as original
from scripts.v6_cache import cached, digest, save
from scripts.v6_language_features import normalize
from scripts.v6_morgan import fingerprint
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

PLAN = original.INPUTS.with_name("persian_plan.json")
ROOT = Path("out/encoder_v6/fa")
CSV = ROOT / "raw" / "speakers.csv"
TEXT = ROOT / "raw" / "shemo.json"
MANIFEST = PLAN.with_name("persian_inputs.json")
SPEECH = PLAN.with_name("persian_features.json")
PRED = PLAN.with_name("persian_predictions.json")
RESULT = PLAN.with_name("persian_test.json")
SPEC = json.loads(PLAN.read_bytes())
SOURCE = SPEC["source"]
ROLES = ("anger", "fear", "happiness", "neutral", "sadness", "surprise")
CODES = "AFHNSW"
AXES = (0, 2, 3, 4, 5, 7)
N = SPEC["prior"]["expected"]["usable"]
FIELDS = {"utterance_id", "file_name", "speaker_id", "gender", "emotion", "label", "split"}


class Entry(NamedTuple):
    id: str
    speaker: str
    label: int
    split: str


def protocol():
    cfg = committed(PLAN)
    old = original.RADIO
    rules = cfg["prior"]["expected"]
    if (
        cfg != SPEC
        or cfg["encoding"]["remote"]
        or cfg["encoding"]["labels"] != dict(zip(ROLES, AXES, strict=True))
        or old["identifiers"] != dict(zip(CODES, (*AXES[:-1], 6), strict=True))
        or rules
        != {"rows": 3000, "excluded": 2, "usable": 2998, "speakers": 87, "training_matches": 0}
        or sum(SOURCE["expected"].values()) != rules["rows"]
    ):
        raise ValueError("Unexpected Persian protocol")
    return cfg | {"prior": cfg["prior"] | rules}


def roster_row(row):
    if set(row) != FIELDS or any(not isinstance(v, str) for v in row.values()):
        raise ValueError("Invalid roster columns")
    key = row["utterance_id"]
    if not re.fullmatch(r"[FM][0-9]{2}[AFHNSW][0-9]{2,}", key):
        raise ValueError("Invalid utterance name")
    i = CODES.index(key[3])
    if (
        row["file_name"] != "data/" + key + ".wav"
        or row["gender"] != key[0]
        or row["speaker_id"] != key[:3]
        or row["emotion"] != ROLES[i]
        or row["label"] != str(i)
        or row["split"] not in {"train", "validation", "test"}
    ):
        raise ValueError("Speaker roster and recording disagree")
    return Entry(key, key[:3], AXES[i], row["split"])


def roster(rows):
    table = {}
    splits = {}
    for row in rows:
        item = roster_row(row)
        if item.id in table or splits.setdefault(item.speaker, item.split) != item.split:
            raise ValueError("Duplicate name or overlapping speakers")
        table[item.id] = item
    if not table:
        raise ValueError("Empty speaker roster")
    return table


def inventory():
    prior = protocol()["prior"]
    for path, key in [(CSV, "roster"), (TEXT, "transcript")]:
        if (
            path.is_symlink()
            or path.stat().st_size != SOURCE[key + "_bytes"]
            or digest(path) != SOURCE[key + "_sha256"]
        ):
            raise ValueError("Changed metadata")
    with CSV.open(encoding="utf-8-sig", newline="") as file:
        table = roster(csv.DictReader(file))
    ids = re.findall(r'^    "([FM][0-9]{2}[AFHNSW][0-9]{2,})": \{', TEXT.read_text(), re.MULTILINE)
    speakers = {r.speaker for r in table.values()}
    if (
        Counter(k[3] for k in table) != SOURCE["expected"]
        or len(speakers) != prior["speakers"]
        or Counter(k[0] for k in speakers) != {k[0].upper(): v for k, v in SOURCE["groups"].items()}
        or len(ids) != len(set(ids))
        or len(ids) != len(table)
        or len(table.keys() & set(ids)) != SOURCE["matching_transcript_ids"]
    ):
        raise ValueError("Speaker inventory or transcript key coverage differs")
    return table


def selected():
    table = inventory()
    blocks = subset.manifest()
    record = committed(subset.INPUTS)
    audit = record["census"]["shemo"]
    if (
        record["rows"]["shemo"] != N
        or audit["training_matches"]
        or audit["excluded"] != 2
        or not record["census"]["stop"]
        or record["primary_passed"]
    ):
        raise ValueError("Unexpected prior integrity audit")
    index = json.loads(original.INDEX.read_bytes())
    seen = set()
    parts = []
    entries = []
    for block, (lang, file, rows) in zip(blocks, original.slices(index), strict=True):
        if lang != "shemo":
            continue
        for archive, name in rows:
            key = PurePosixPath(name).stem
            src = original.parse(archive, name)
            if (
                key in seen
                or key not in table
                or src.actor != table[key].speaker
                or (7 if src.emotion == 6 else src.emotion) != table[key].label
            ):
                raise ValueError("Duplicate, missing or mislabeled signal")
            seen.add(key)
        kept = list(compress(rows, block["keep"]))
        if block["file"] != file or len(kept) != block["n"]:
            raise ValueError("Prior transfer order differs")
        parts.append((block, kept))
        entries.extend(table[PurePosixPath(name).stem] for _, name in kept)
    if (
        seen != table.keys()
        or len(entries) != N
        or len({e.speaker for e in entries}) != 87
        or set(AXES) != {e.label for e in entries}
    ):
        raise ValueError("Incomplete retained roster")
    return parts, entries


def timeline(ids):
    if ids.ndim != 1 or ids.dtype.kind not in "ui" or not ids.size:
        raise ValueError("Missing speaker identities")
    actors, counts = np.unique(ids, return_counts=True)
    donors = actors[counts >= 8]
    if not np.array_equal(actors, np.arange(len(actors))) or len(donors) < 2:
        raise ValueError("Unmatched enrollment histories")
    seeds = SPEC["history"]["seeds"]
    clock = np.full((len(seeds), len(ids)), -1, np.int32)
    own = np.full((*clock.shape, 8), -1, np.int32)
    foreign = np.full_like(own, -1)
    for d, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        order = [rng.permutation(np.flatnonzero(ids == a)) for a in actors]
        for a, rows in enumerate(order):
            other = order[rng.choice(donors[donors != a])]
            for t, i in enumerate(rows):
                amount = min(t, 8)
                end = min(t, len(other))
                clock[d, i] = t
                own[d, i, :amount] = rows[t - amount : t]
                foreign[d, i, :amount] = other[end - amount : end]
    if (clock < 0).any() or not np.array_equal(own < 0, foreign < 0):
        raise ValueError("Invalid turn locations")
    return {"actors": ids, "rounds": clock, "self": own, "foreign": foreign}


def schedule(entries):
    speakers = sorted({e.speaker for e in entries})
    index = {k: i for i, k in enumerate(speakers)}
    return timeline(np.array([index[e.speaker] for e in entries], np.int32))


def signal(blob):
    with sf.SoundFile(io.BytesIO(blob)) as sound:
        sr = sound.samplerate
        if (
            sr not in (22050, 44100)
            or sound.format not in ("WAV", "WAVEX")
            or sound.channels != 1
            or sound.subtype != "PCM_16"
            or sound.frames > sr * original.RADIO["window_seconds"]
        ):
            raise ValueError("Unexpected audio format")
        x = sound.read(dtype="float32")
        if len(x) != sound.frames:
            raise ValueError("Incomplete PCM")
    x = normalize(x, sr)
    return x[: len(x) // 1280 * 1280], sr


def require_frames(waves, bank):
    ticks = np.array([len(w) // 1280 for w in waves], np.int32)
    if (
        not waves
        or set(bank) != {"frames", "ticks"}
        or not np.array_equal(bank["ticks"], ticks)
        or bank["ticks"].dtype.kind not in "ui"
        or bank["frames"].dtype != np.float32
        or min(ticks) < 1
        or any(
            x.shape != (1280 * t,) or x.dtype != np.float32 or not np.isfinite(x).all()
            for x, t in zip(waves, ticks, strict=True)
        )
    ):
        raise ValueError("Different recording layout")
    frames = np.concatenate([extract_causal_frames(x)[0] for x in waves])
    if not np.array_equal(frames, bank["frames"]):
        raise ValueError("Acoustic input differs from the earlier study")
    return ticks


def identity(entries):
    paths = [
        PLAN,
        Path(__file__),
        original.dev.PLAN,
        original.INDEX,
        subset.INPUTS,
        subset.MASK,
        CSV,
        TEXT,
        Path(subset.__file__),
        Path(original.__file__),
        Path("scripts/v6_language_features.py"),
        Path("src/adaptive_s2s/causal_prosody.py"),
    ]
    return {
        "files": {str(f): digest(f) for f in paths},
        "order": hashlib.sha256("\n".join(x.id for x in entries).encode()).hexdigest(),
        "schedule": {k: fingerprint(v) for k, v in schedule(entries).items()},
    }


def block(parts, meta, j, archives=None):
    if j not in range(len(parts)):
        raise ValueError("Unknown acoustic block")
    spec, rows = parts[j]
    path = ROOT / "signals" / spec["file"]
    stamp = meta | {"block": j, "prior": spec["sha"]}
    if archives is not None and not path.exists() and not path.with_suffix(".json").exists():
        if MANIFEST.exists() or PRED.exists():
            raise ValueError("Acoustic inputs already sealed")
        waves, rates = zip(*(signal(archives[key].read(name)) for key, name in rows), strict=True)
        ticks = require_frames(waves, subset.bank(spec))
        save(
            path,
            stamp,
            {"audio": np.concatenate(waves), "ticks": ticks, "rates": np.asarray(rates, np.int32)},
        )
    if path.is_symlink() or not cached(path, stamp):
        raise ValueError("Changed Persian signal archive")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive) != {"audio", "ticks", "rates"}:
            raise ValueError("Changed acoustic fields")
        x, ticks, rates = archive["audio"], archive["ticks"], archive["rates"]
    if (
        ticks.shape != (len(rows),)
        or ticks.dtype != np.int32
        or ticks.min() < 1
        or x.dtype != np.float32
        or x.shape != (ticks.sum() * 1280,)
        or not np.isfinite(x).all()
        or rates.dtype != np.int32
        or rates.shape != ticks.shape
        or not np.isin(rates, [22050, 44100]).all()
    ):
        raise ValueError("Changed Persian signal boundaries")
    return np.split(x, ticks.cumsum()[:-1] * 1280), ticks, rates, digest(path)


def packet(build=False):
    parts, entries = selected()
    meta = identity(entries)
    index = json.loads(original.INDEX.read_bytes())
    hashes = set()
    rows = []
    sources = {}
    rates = Counter()
    with ExitStack() as stack:
        archives = {}
        for k in original.RADIO["sex_order"]:
            path = original.archive_path(k)
            sources[k] = original.archive_sha(k, path)
            archives[k] = stack.enter_context(zipfile.ZipFile(path))
            if original.clips(archives[k], k) != index[k]:
                raise ValueError("Unexpected input order")
        for j, (spec, _) in enumerate(parts):
            waves, ticks, sr, sha = block(parts, meta, j, archives if build else None)
            require_frames(waves, subset.bank(spec))
            rates.update(map(str, sr))
            hashes.update(map(fingerprint, waves))
            rows.append({"n": len(waves), "ticks": int(ticks.sum()), "sha": sha})
            if (j + 1) % 10 == 0:
                print(j + 1, len(parts), flush=True)
    if len(hashes) != N or identity(entries) != meta:
        raise ValueError("Duplicate retained PCM or stale source")
    return {
        "inputs": meta,
        "archives": sources,
        "rows": len(entries),
        "speakers": len({x.speaker for x in entries}),
        "matching_keys": SOURCE["matching_transcript_ids"],
        "excluded": 2,
        "blocks": rows,
        "rates": dict(rates),
        "ticks": sum(r["ticks"] for r in rows),
        "scope": SPEC["policy"],
    }


def main(build):
    if build and MANIFEST.exists():
        raise ValueError("Already sealed")
    out = packet(build)
    if build:
        write_once(MANIFEST, out)
    elif out != committed(MANIFEST):
        raise ValueError("Different replayed Persian inputs")
    print(out["rows"], out["ticks"], out["rates"], digest(MANIFEST))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    main(parser.parse_args().build)
