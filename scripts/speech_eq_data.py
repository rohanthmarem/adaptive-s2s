import argparse
import hashlib
import io
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import speech_eq_source as source
from scripts.v6_cache import digest

ROOT = source.ROOT
DESIGN = source.BASE / "plan.json"
PLAN = json.loads(DESIGN.read_bytes())
FEATURES = ROOT / "features"
INDEX = ROOT / "index.json"
KEY = ROOT / "answers.json"
SCORE_FIELDS = ("seconds", "dbfs", "pitch_spread_st", "bytes")


def identity(value):
    return hashlib.sha256(
        value if isinstance(value, bytes) else value.encode()
    ).hexdigest()


def separate(row):
    turns = row["conversation"]
    if len(turns) != 6:
        raise ValueError("Expected a six-turn dialogue")
    audio = []
    key = []
    for n, turn in enumerate(turns, 1):
        pair = n in (4, 6)
        if (
            turn["sentence_number"] != n
            or turn["speaker"] != f"speaker{1 if n % 2 else 2}"
            or turn["has_high_low_options"] is not pair
        ):
            raise ValueError("Bad dialogue order or role")
        parts = [turn["audio_high"], turn["audio_low"]]
        clips = [a for a in parts if a]
        if (
            not all(isinstance(a, bytes) for a in clips)
            or len(set(clips)) != 1 + int(pair)
            or len(clips) != 1 + int(pair)
        ):
            raise ValueError("Bad candidate audio")
        if pair:
            clips.sort(key=identity)
            key.append(clips.index(parts[0]))
        audio.extend(clips)
    item = {
        "id": identity(row["dataset_id"]),
        "voice": row["speaker2_voice"],
        "scale": row["eq_scale"],
        "scenario": identity(row["scenario_description"]),
        "context": identity(row["scenario_context"]),
        "clips": [identity(x) for x in audio],
    }
    return audio, item, key


def read_input(path):
    import pyarrow.parquet as pq

    fields = [
        "audio_high",
        "audio_low",
        "sentence_number",
        "speaker",
        "has_high_low_options",
    ]
    columns = [
        "dataset_id",
        "speaker2_voice",
        "eq_scale",
        "scenario_description",
        "scenario_context",
    ]
    columns += [f"conversation.list.element.{name}" for name in fields]
    with pq.ParquetFile(path, pre_buffer=False, buffer_size=65536) as f:
        for batch in f.iter_batches(batch_size=1, columns=columns, use_threads=False):
            yield separate(batch.to_pylist()[0])


def acoustics(raw):
    import soundfile as sf
    import soxr

    from adaptive_s2s.causal_prosody import BANDS, HOP, extract_causal_frames

    x, rate = sf.read(io.BytesIO(raw), dtype="float32")
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or rate < 8000:
        raise ValueError("Expected mono speech")
    seconds = len(x) / rate
    y = soxr.resample(x, rate, PLAN["sample_rate"])
    loudness = 10 * math.log10(max(1e-12, np.mean(y.astype(np.float64) ** 2)))
    frames, aux, _ = extract_causal_frames(np.pad(y, (0, -len(y) % 1280)))
    voiced = (frames[:, BANDS + 4] > 0) & (np.arange(len(frames)) < len(y) // HOP)
    pitch = aux["f0"][voiced & (aux["f0"] > 0)]
    spread = float(np.std(12 * np.log2(pitch.astype(float)))) if len(pitch) else 0.0
    return frames.astype(np.float16), [seconds, loudness, spread, len(raw)]


def sources():
    paths = [
        source.PLAN,
        DESIGN,
        Path(__file__),
        Path(source.__file__),
        Path("src/adaptive_s2s/causal_prosody.py"),
    ]
    return {str(path): digest(path) for path in paths}


def strict_write(path, meta):
    body = (
        json.dumps(
            meta,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    )
    if path.exists():
        if path.read_bytes() != body.encode():
            raise ValueError(f"Refusing to change {path}")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(body)
    tmp.replace(path)


def store_group(k, items, inputs):
    path = FEATURES / f"eq_{k:04d}.npz"
    receipt = path.with_suffix(".json")
    base = {
        "name": path.name,
        "clips": 8 * len(items),
        "code": inputs,
        "identity": identity(
            json.dumps([info for _, info, _ in items], sort_keys=True)
        ),
    }
    if receipt.exists():
        row = json.loads(receipt.read_bytes())
        if any(row[key] != val for key, val in base.items()) or row["sha"] != digest(
            path
        ):
            raise ValueError("Changed acoustic shard")
        return row
    features = []
    stats = []
    for audio, _, _ in items:
        for raw in audio:
            f, s = acoustics(raw)
            features.append(f)
            stats.append(s)
    lengths = np.array([len(f) // 4 for f in features], np.int32)
    np.savez(path, x=np.concatenate(features), ticks=lengths)
    part = base | {
        "sha": digest(path),
        "ticks": int(sum(map(int, lengths))),
        "stats": stats,
    }
    strict_write(receipt, part)
    return part


def validate(rows):
    spec = source.SPEC
    counts = Counter(x["scale"] for x in rows)
    if (
        len(rows) != spec["dialogues"]
        or len({x["id"] for x in rows}) != len(rows)
        or len(counts) != spec["eq_subscales"]
        or set(counts.values()) != {spec["per_subscale"]}
        or any(len(x["clips"]) != 8 for x in rows)
    ):
        raise ValueError("Incomplete or duplicate SpeechEQ dialogue")


def extract(seconds):
    from itertools import islice

    start = time.monotonic()
    FEATURES.mkdir(parents=True, exist_ok=True)
    parts = []
    info = []
    key = []
    inputs = sources()
    for shard in source.shards():
        rows = read_input(shard)
        while group := tuple(islice(rows, PLAN["shard_dialogues"])):
            if time.monotonic() - start >= seconds:
                return
            part = store_group(len(parts), group, inputs)
            parts.append(part)
            info.extend(row for _, row, _ in group)
            key.extend(gold for _, _, gold in group)
            print(
                len(info), part["ticks"], round(time.monotonic() - start, 2), flush=True
            )
    validate(info)
    if sources() != inputs:
        raise RuntimeError("Input changed while extracting features")
    strict_write(KEY, key)
    strict_write(
        INDEX,
        {
            "code": inputs,
            "recordings": info,
            "shards": parts,
            "key_sha": digest(KEY),
            "columns": SCORE_FIELDS,
        },
    )


def index():
    meta = json.loads(INDEX.read_bytes())
    if meta["code"] != sources() or meta["columns"] != list(SCORE_FIELDS):
        raise ValueError("Changed evaluation inputs")
    validate(meta["recordings"])
    cursor = 0
    for part in meta["shards"]:
        rows = meta["recordings"][cursor : cursor + part["clips"] // 8]
        cursor += len(rows)
        if (
            part["clips"] != len(rows) * 8
            or part["code"] != meta["code"]
            or identity(json.dumps(rows, sort_keys=True)) != part["identity"]
            or len(part["stats"]) != len(rows) * 8
            or not np.isfinite(part["stats"]).all()
        ):
            raise ValueError("Changed dialogue order or acoustic inventory")
    if cursor != len(meta["recordings"]):
        raise ValueError("Missing dialogue shards")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=float("inf"))
    extract(parser.parse_args().seconds)
