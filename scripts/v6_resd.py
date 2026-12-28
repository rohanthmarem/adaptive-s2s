import argparse
import hashlib
import io
import json
import time
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts import v6_language_features as features
from scripts.v6_cache import cached, digest, save
from scripts.v6_rav_ratings_data import committed

ROOT = Path("out/encoder_v6/resd")
PLAN = Path("experiments/encoder_v6/resd_plan.json")
SPEC = json.loads(PLAN.read_bytes())
INPUTS = PLAN.with_name("resd_inputs.json")
SEALED = PLAN.with_name("resd_predictions.json")
INDEX = ROOT / "index.json"
RATE = SPEC["audio"]["rate"]
BATCH = SPEC["audio"]["batch"]
SPLITS = ("train", "test")


def lock(path, value):
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != payload:
            raise ValueError("Different locked evidence")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as fp:
        fp.write(payload)


def protocol():
    if committed(PLAN) != SPEC or RATE != features.RATE:
        raise ValueError("Unexpected Russian protocol")
    for name, want in SPEC["sources"].items():
        if digest(Path(name)) != want:
            raise ValueError(f"Changed prerequisite {name}")
    return {"plan": digest(PLAN), "source": digest(Path(__file__))}


def source(split):
    return ROOT / Path(SPEC["split"][split]["path"]).name


def verify(path, expected):
    if path.stat().st_size != expected["bytes"] or digest(path) != expected["sha"]:
        raise ValueError("Corrupted speech shard")


def pull(split):
    import requests

    item = SPEC["split"][split]
    dest = source(split)
    if dest.exists():
        verify(dest, item)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    url = f"{SPEC['source']}/resolve/{SPEC['revision']}/{item['path']}"
    off = part.stat().st_size if part.exists() else 0
    size = item["bytes"]
    if off < size:
        headers = {"Accept-Encoding": "identity"}
        if off:
            headers["Range"] = f"bytes={off}-"
        with requests.get(url, stream=True, headers=headers, timeout=(6, 18)) as r:
            r.raise_for_status()
            if r.status_code == 200:
                off = 0
            elif (
                r.status_code != 206
                or r.headers.get("Content-Range") != f"bytes {off}-{size - 1}/{size}"
            ):
                raise ValueError("Incomplete shard range")
            with part.open("ab" if off else "wb") as fp:
                if fp.tell() != off:
                    raise ValueError("Partial download changed")
                for chunk in r.iter_content(1 << 20):
                    if fp.tell() + len(chunk) > size:
                        raise ValueError("Invalid archive size")
                    fp.write(chunk)
    verify(part, item)
    part.replace(dest)
    print(split, size, "verified", flush=True)


def column(split, name, *, locked=False):
    import pyarrow.parquet as pq

    if name != "speech" and (name != "emotion" or split != "train" and not locked):
        raise ValueError("Column unavailable")
    if split == "test" and name == "emotion":
        committed(SEALED)
    path = source(split)
    item = SPEC["split"][split]
    verify(path, item)
    select = "speech.bytes" if name == "speech" else name
    with pq.ParquetFile(path, pre_buffer=False, memory_map=False, buffer_size=65536) as reader:
        if reader.metadata.num_rows != item["rows"]:
            raise ValueError("Unexpected cohort size")
        for batch in reader.iter_batches(batch_size=8, columns=[select], use_threads=False):
            if batch.schema.names != [name]:
                raise ValueError("Column projection failed")
            values = batch.column(0)
            if name == "speech":
                values = values.field("bytes")
            for item in values:
                yield item.as_py()


def decode(blob):
    if not isinstance(blob, bytes):
        raise TypeError("Expected embedded audio")
    try:
        with sf.SoundFile(io.BytesIO(blob)) as audio:
            sr = audio.samplerate
            if (
                sr not in SPEC["audio"]["sample_rates"]
                or audio.channels not in (1, 2)
                or len(audio) > sr * SPEC["audio"]["maximum_seconds"]
            ):
                raise ValueError("Invalid recording")
            x = audio.read(dtype="float32", always_2d=True)
            if len(x) != len(audio):
                raise ValueError("Truncated recording")
    except sf.LibsndfileError as exc:
        raise ValueError("Undecodable recording") from exc
    return features.normalize(x.mean(1), sr), sr


def identity(signal):
    return hashlib.sha256(signal.astype("<f4", copy=False)).hexdigest()


def overlap(train, test):
    seen = set(train)
    prior = set()
    mask = []
    for item in test:
        mask.append(item not in prior and item not in seen)
        prior.add(item)
    return {
        "train_duplicates": len(train) - len(seen),
        "test_duplicates": len(test) - len(prior),
        "test_in_train": sum(v in seen for v in test),
        "kept": sum(mask),
    }, np.array(mask, dtype=bool)


def lengths(arm, sizes):
    if arm == "duration_rms":
        return np.ones(len(sizes), dtype=np.int64)
    if arm == "emotion2vec_base":
        return (sizes - 400) // 320 + 1
    if arm not in SPEC["features"]:
        raise ValueError("Unknown encoder")
    return sizes // 1280 * (4 if arm == "causal42" else 1)


def waves(saved, item):
    x = saved["pcm"]
    if (
        x.ndim != 1
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or len(x) != sum(item["sizes"])
    ):
        raise ValueError("Invalid cached audio")
    audio = np.split(x, np.cumsum(item["sizes"])[:-1])
    if [identity(w) for w in audio] != item["ids"]:
        raise ValueError("Changed PCM order")
    return audio


def cache_path(part, arm):
    return ROOT / arm / f"{part['split']}_{part['start']:04}.npz"


def prepare():
    p = protocol()
    blocks = []
    ids = {}
    for split in SPLITS:
        ids[split] = []
        reader = column(split, "speech")
        for start in range(0, SPEC["split"][split]["rows"], BATCH):
            chunk = [decode(v) for v in islice(reader, BATCH)]
            block = {
                "split": split,
                "start": start,
                "rates": [sr for _, sr in chunk],
                "sizes": [len(x) for x, _ in chunk],
                "ids": [identity(x) for x, _ in chunk],
            }
            path = cache_path(block, "pcm")
            if not cached(path, block | p):
                save(path, block | p, {"pcm": np.concatenate([x for x, _ in chunk])})
            blocks.append(block | {"sha": digest(path)})
            ids[split].extend(block["ids"])
        if len(ids[split]) != SPEC["split"][split]["rows"] or next(reader, None) is not None:
            raise ValueError("Audio row count changed")
    train = list(column("train", "emotion"))
    if (
        any(not isinstance(v, str) or not v for v in train)
        or len(set(train)) != SPEC["labels"]["classes"]
        or len(train) != len(ids["train"])
    ):
        raise ValueError("Training class inventory changed")
    lock(INDEX, {"blocks": blocks, "train": train})
    audit = {}
    for split in SPLITS:
        group = [b for b in blocks if b["split"] == split]
        audit[split] = {
            "rates": dict(Counter(str(v) for b in group for v in b["rates"])),
            "rows": len(ids[split]),
            "samples": sum(sum(b["sizes"]) for b in group),
            "max_samples": max(max(b["sizes"]) for b in group),
        }
    p.update(
        index=digest(INDEX),
        classes=sorted(set(train)),
        audio=audit,
        overlap=overlap(*ids.values())[0],
    )
    lock(INPUTS, p)
    print(audit, p["overlap"], flush=True)


def inventory():
    stamp = committed(INPUTS)
    if stamp["index"] != digest(INDEX) or (stamp | protocol()) != stamp:
        raise ValueError("Changed audio or protocol")
    return json.loads(INDEX.read_bytes())


def binding(block, arm):
    raw = arm not in ("duration_rms", "causal42", "emotion2vec_base")
    if raw:
        prior = verified(block, "causal42")
        dep = digest(prior)
    else:
        dep = block["sha"]
    return {
        "lock": digest(INPUTS),
        "split": block["split"],
        "start": block["start"],
        "arm": arm,
        "upstream": dep,
        "model": SPEC["models"].get(arm),
    }


def verified(block, arm):
    path = cache_path(block, arm)
    if not cached(path, binding(block, arm)):
        raise ValueError(f"Missing or changed {arm} features")
    return path


def validate(block, arm, bank):
    lens = lengths(arm, np.asarray(block["sizes"]))
    states = bank["states"]
    if (
        not np.array_equal(bank["lengths"], lens)
        or states.dtype != np.float16
        or states.ndim != 2
        or len(states) != lens.sum()
        or not np.isfinite(states).all()
    ):
        raise ValueError("Invalid representation")


def represent(block, arm, model):
    if arm in ("duration_rms", "causal42", "emotion2vec_base"):
        path = cache_path(block, "pcm")
        if digest(path) != block["sha"]:
            raise ValueError("Changed input")
        with np.load(path) as saved:
            signals = waves(saved, block)
        if arm == "duration_rms":
            return features.energy(signals)
        if arm == "causal42":
            return features.acoustics(signals)
        return features.teacher_states(model, signals)
    with np.load(verified(block, "causal42")) as saved:
        return features.local_states(model, saved["states"], saved["lengths"])


def extract(arm, seconds):
    import torch

    torch.set_num_threads(1)
    start = time.monotonic()
    record = inventory()
    checkpoint = features.checkpoint(arm)
    if checkpoint and digest(checkpoint) != SPEC["models"][arm]:
        raise ValueError("Unregistered encoder")
    model = None
    for block in record["blocks"]:
        path = cache_path(block, arm)
        meta = binding(block, arm)
        if cached(path, meta):
            continue
        if time.monotonic() - start >= seconds:
            print("Paused", arm, block["split"], block["start"])
            return
        with torch.inference_mode():
            if checkpoint and model is None:
                model = features.model_fn(arm)
            bank = represent(block, arm, model)
            validate(block, arm, bank)
        save(path, meta, bank)
        print(
            arm,
            block["split"],
            block["start"],
            bank["states"].shape,
            round(time.monotonic() - start, 2),
            flush=True,
        )
        del bank


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pull", "prepare", *SPEC["features"]])
    parser.add_argument("--seconds", type=int, default=1200)
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("Expected positive budget")
    if args.stage == "pull":
        protocol()
        for split in SPLITS:
            pull(split)
    elif args.stage == "prepare":
        prepare()
    else:
        extract(args.stage, args.seconds)
