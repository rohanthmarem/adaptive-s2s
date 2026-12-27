import argparse
import hashlib
import io
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from scripts import ears_protocol as ep
from scripts.v6_cache import cached, digest, save

PLAN = ep.BASE / "voice_plan.json"
SPEC = json.loads(PLAN.read_bytes())
REFERENCE = SPEC["reference"]
STYLES = REFERENCE["style"]
ROOT = ep.WORK / "voice"
SOURCES = ("expresso", *REFERENCE["additional_sources"])
TEST = "delivery"
SAMPLES = SPEC["alignment"]["complete_tick_samples"]


def signature(name):
    return {
        "partition": name,
        "protocol": digest(ep.PLAN_FILE),
        "reference": digest(PLAN),
        "source": digest(Path(__file__)),
        "reader": digest(Path(ep.__file__)),
        "frames": digest(Path("src/adaptive_s2s/causal_prosody.py")),
    }


def validated(path):
    if digest(path) != SPEC["hashes"][path.as_posix()]:
        raise ValueError(f"Unverified source: {path}")
    return path


def matched(records):
    groups = defaultdict(lambda: defaultdict(list))
    for r in records:
        text = re.sub("[^a-z]", "", re.sub("<[^>]+>", "", r["text"].lower()))
        if text:
            groups[r["speaker_id"], text][r["style"]].append(r)
    outputs, texts = [], set()
    for (_, text), readings in sorted(groups.items()):
        if set(readings) != set(STYLES) or any(len(x) != 1 for x in readings.values()):
            continue
        if text in texts:
            raise ValueError("Text in more than one actor fold")
        texts.add(text)
        outputs.extend(readings[style][0] for style in STYLES)
    return outputs


def read(blob):
    x, rate = sf.read(io.BytesIO(blob), dtype="float32")
    if x.ndim != 1 or not np.isfinite(x).all() or len(x) * 16000 < SAMPLES * rate:
        raise ValueError("Invalid mono speech")
    return soxr.resample(x, rate, 16000) if rate != 16000 else x


def split(audio):
    width = 2 * SAMPLES
    if len(audio) < 2 * width:
        raise ValueError("Packed pair too short")
    start = len(audio) // 4
    power = np.r_[0, np.cumsum(audio.astype(np.float64) ** 2)]
    energy = power[width:] - power[:-width]
    candidates = np.arange(start, len(audio) - start + 1, 160)
    costs = energy[candidates - width // 2]
    i = np.lexsort((np.abs(candidates - len(audio) // 2), costs))[0]
    mid = int(candidates[i])
    return audio[:mid], audio[mid:]


def validate_bank(rows, frames, lengths):
    if (
        not rows
        or frames.ndim != 2
        or frames.shape != (lengths.sum(), 42)
        or lengths.shape != (len(rows),)
        or np.any(lengths % 4)
        or np.any(lengths <= 0)
        or frames.dtype != np.float16
        or not np.isfinite(frames).all()
    ):
        raise ValueError("Invalid frames or changed 80 ms tick clock")


def path(root, name):
    return root / (name + ".npz")


def pack(root, name, features, rows, key):
    frames = np.concatenate(features)
    lengths = np.array(list(map(len, features)))
    validate_bank(rows, frames, lengths)
    records = np.frombuffer(json.dumps(rows, sort_keys=True).encode(), dtype=np.uint8)
    save(path(root, name), key, {"frames": frames, "lengths": lengths, "rows": records})


def unpack(root, name, key):
    target = path(root, name)
    if not cached(target, key):
        raise ValueError(f"Missing or stale voice bank {name}")
    with np.load(target) as state:
        rows = json.loads(state["rows"].tobytes())
        frames, lengths = state["frames"], state["lengths"]
    validate_bank(rows, frames, lengths)
    return rows, frames, lengths


def wave_features(audio):
    from adaptive_s2s.causal_prosody import extract_causal_frames

    end = len(audio) // SAMPLES * SAMPLES
    frames, _, _ = extract_causal_frames(audio[:end])
    if not end or len(frames) * 320 != end:
        raise ValueError("Waveform is too short or misaligned")
    return frames.astype(np.float16)


def express_sources(root):
    import pyarrow.parquet as pq

    from scripts import v6_focus_source as source

    if (
        source.SPEC["revision"] != REFERENCE["revision"]
        or source.SPEC["audio"] != REFERENCE["dataset"]
    ):
        raise ValueError("Different Expresso release")
    root.mkdir(parents=True, exist_ok=True)
    files, records = [], []
    for i in range(12):
        group = REFERENCE["groups_by_shard_modulo_3"][i % 3]
        raw = source.shard(root, i, group)
        table = pq.ParquetFile(raw, pre_buffer=False)
        files.append((table, group))
        for batch in table.iter_batches(
            batch_size=100,
            columns=["text", "speaker_id", "id", "style"],
            row_groups=group,
            use_threads=False,
        ):
            records.extend(batch.to_pylist())
    selected = matched(records)
    if len(selected) != REFERENCE["utterances"] * len(STYLES):
        raise ValueError("Incomplete paired readings")
    return files, selected


def expresso():
    files, selected = express_sources(Path(REFERENCE["shared_path"]))
    keep = {r["id"] for r in selected}
    store = {}
    for table, groups in files:
        for batch in table.iter_batches(
            batch_size=2, columns=["audio", "id"], row_groups=groups, use_threads=False
        ):
            for item in batch.to_pylist():
                code = item["id"]
                if code in keep:
                    if code in store:
                        raise ValueError("Duplicated delivery file")
                    blob = item["audio"]["bytes"]
                    audio = read(blob)
                    store[code] = wave_features(audio), hashlib.sha256(blob).hexdigest()
    for rec in selected:
        frames, sha = store[rec["id"]]
        yield (
            frames,
            {
                "id": rec["id"],
                "speaker": rec["speaker_id"],
                "label": rec["style"],
                "source": sha,
                "text": re.sub("<[^>]+>", "", rec["text"]),
            },
        )


def actors(name):
    if name == "ravdess":
        root = Path("out/causal_prosody_v4/cache")
        prefix = "affect_"
    else:
        root = Path("data/multiemotion") / name
        prefix = ""
    records, frames, mask = [
        validated(root / (prefix + key))
        for key in ("meta.json", "x20_f16.npy", "mask.npy")
    ]
    rows = json.loads(records.read_bytes())
    data, valid = (np.load(file, mmap_mode="r") for file in (frames, mask))
    t = REFERENCE["max_source_ticks"]
    if valid.shape != (len(rows), t) or data.shape != (len(rows), 4 * t, 42):
        raise ValueError("Reference metadata and frames disagree")
    count = 0
    for i, row in enumerate(rows):
        if row["corpus"] != name or row["fold"] not in REFERENCE["folds"]:
            continue
        n = int(valid[i].sum())
        if not np.array_equal(np.arange(t) < n, valid[i]) or row["n_ticks"] != n:
            raise ValueError("Non-contiguous speech mask")
        count += 1
        yield (
            data[i, : 4 * n],
            {
                "id": row["id"],
                "speaker": row["speaker"],
                "label": row["label"],
                "strong": "_strong_" in row["id"],
            },
        )
    if count != REFERENCE["additional_sources"][name]:
        raise ValueError("Source exposure changed")


def delivery():
    count, pieces = 0, 0
    for name in ("compare_delivery", "vocal_affect"):
        for q, blobs in ep.questions(name):
            if q.task not in ep.PLAN["parts"]["voice"]:
                continue
            audio = tuple(read(blob) for blob in blobs)
            if q.task == "style_clip" and len(audio) == 1:
                audio = split(audio[0])
            if len(audio) != 1 + (q.task == "style_clip"):
                raise ValueError("Bad question audio count")
            count += 1
            for pos, x in enumerate(audio):
                pieces += 1
                yield (
                    wave_features(x),
                    {"set": name, "row": q.row, "position": pos, "samples": len(x)},
                )
    if (count, pieces) != (600, 800):
        raise ValueError("Benchmark rows changed")


def generate(name):
    key = signature(name)
    if cached(path(ROOT, name), key):
        return
    if name == TEST:
        entries = delivery()
    elif name == "expresso":
        entries = expresso()
    else:
        entries = actors(name)
    frames, rows = zip(*entries, strict=True)
    pack(ROOT, name, frames, rows, key)
    print(
        name,
        len(rows),
        sum(map(len, frames)) // 4,
        digest(path(ROOT, name)),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("reference", TEST))
    for name in SOURCES if parser.parse_args().stage == "reference" else (TEST,):
        generate(name)
