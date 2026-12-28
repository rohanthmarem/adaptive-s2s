import argparse
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import run_v6_resolution as job
from scripts import v6_language_data as language
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

ROOT = job.ROOT / "speech"
PANEL = job.PLAN.with_name("resolution_speech.json")
METADATA = "adfhs"


def decode(name, label):
    match = re.fullmatch(r"([adfhs])(0[1-9]|1[0-9]|20) \((0?[1-6])\)([ab]?)\.wav", name)
    if not match or label != METADATA.index(match[1]):
        raise ValueError("Unknown or conflicting AESDD identity")
    return int(match[3]), int(match[2]), label, match[4]


def validate_rows(rows, expected):
    if len(rows) != expected or len(set(rows)) != expected:
        raise ValueError("Missing or repeated AESDD item")


def folds(groups, seed, mode):
    if mode == "clip":
        yield from language.folds(groups, seed, "clip")
        return
    if mode != "speaker":
        raise ValueError("Unknown fold regime")
    ids = np.asarray(groups)
    keys = np.random.default_rng(seed).permutation(np.unique(ids))
    if len(keys) < 3:
        raise ValueError("Too few speakers for independent validation")
    for i, key in enumerate(keys):
        test = ids == key
        validation = ids == keys[(i + 1) % len(keys)]
        yield np.flatnonzero(~(test | validation)), np.flatnonzero(validation), np.flatnonzero(test)


def identities(waves, rows):
    keys = []
    speakers = {}
    for wave, row in zip(waves, rows, strict=True):
        key = hashlib.sha256(np.ascontiguousarray(wave, dtype="<f4").tobytes()).hexdigest()
        if speakers.setdefault(key, row[0]) != row[0]:
            raise ValueError("Same waveform assigned to more than one speaker")
        keys.append(key)
    return keys


def archive():
    spec = job.design()["evaluation"]["archives"]["primary"]
    return ROOT / Path(spec["path"]).name, spec


def pull():
    from time import monotonic

    import requests

    target, spec = archive()
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temp = target.with_suffix(".part")
        start = monotonic()
        with requests.get(spec["url"], timeout=(5, 15), stream=True) as response:
            if response.status_code != 200:
                raise OSError(f"AESDD unavailable ({response.status_code})")
            with temp.open("wb") as f:
                for block in response.iter_content(2**20):
                    f.write(block)
                    if f.tell() > spec["bytes"] or monotonic() - start > 150:
                        raise ValueError("Archive exceeds fixed resource budget")
        if digest(temp) != spec["sha256"]:
            raise ValueError("Unexpected speech archive")
        temp.replace(target)
    return header()


def open_archive():
    import pyarrow.parquet as pq

    path, spec = archive()
    if path.stat().st_size != spec["bytes"] or digest(path) != spec["sha256"]:
        raise ValueError("Speech archive changed")
    return pq.ParquetFile(path, memory_map=True)


def rows():
    spec = job.design()["evaluation"]
    f = open_archive()
    features = json.loads(f.schema_arrow.metadata[b"huggingface"])["info"]["features"]
    if features["label"]["names"] != spec["classes"]:
        raise ValueError("Inconsistent emotion map")
    records = f.read(columns=["audio.path", "label"], use_threads=False).to_pylist()
    result = [decode(x["audio"]["path"], x["label"]) for x in records]
    validate_rows(result, spec["denominator"])
    return result


def fold_hash(speakers, seed, mode):
    h = hashlib.sha256()
    for split in folds(speakers, seed, mode):
        for part in split:
            h.update(np.asarray([len(part), *part], dtype="<i8").tobytes())
    return h.hexdigest()


def header():
    plan = job.design()
    data = rows()
    speakers = np.array([row[0] for row in data])
    y = np.array([row[2] for row in data])
    if len(set(speakers)) not in plan["evaluation"]["reported_speakers"] or any(
        len(set(y[speakers == k])) != 5 for k in set(speakers)
    ):
        raise ValueError("Unexpected number of speakers or missing classes")
    return {
        "plan": digest(job.PLAN),
        "sha": plan["evaluation"]["archives"]["primary"]["sha256"],
        "script": digest(Path(__file__)),
        "rows": len(data),
        "identities": hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest(),
        "per_speaker": sorted(int(x) for x in Counter(speakers).values()),
        "actors": len(set(speakers)),
        "per_emotion": np.bincount(y).tolist(),
        "improvised": sum(r[1] == 20 for r in data),
        "variants": sum(bool(r[3]) for r in data),
        "folds": {
            mode: [fold_hash(speakers, seed, mode) for seed in plan["evaluation"]["paired_seeds"]]
            for mode in ("speaker", "clip")
        },
    }


def verified():
    if committed(PANEL) != header():
        raise ValueError("AESDD archive or folds changed")
    return rows()


def audio():
    import soundfile as sf

    from scripts import v6_language_features as features
    from scripts import v6_resolution_seal as seal

    seal.sealed()
    panel = verified()
    f = open_archive()
    signals = []
    for batch in f.iter_batches(batch_size=8, use_threads=False, columns=["audio", "label"]):
        for row in batch.to_pylist():
            item = row["audio"]
            if decode(item["path"], row["label"]) != panel[len(signals)]:
                raise ValueError("Audio order changed")
            x, sr = sf.read(io.BytesIO(item["bytes"]), dtype="float32")
            if x.ndim == 2:
                x = x.mean(axis=1)
            signals.append(features.normalize(x, sr))
    return signals, identities(signals, panel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("pull", "verify"))
    args = parser.parse_args()
    if args.action == "pull":
        data = pull()
        write_once(PANEL, data)
    else:
        verified()
        data = committed(PANEL)
    print(data["rows"], data["actors"], data["per_speaker"], data["per_emotion"], digest(PANEL))
