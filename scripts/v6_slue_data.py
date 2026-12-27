import argparse
import io
import json
import re
import shutil
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from scripts.v6_cache import cached, digest, save

ROOT = Path("out/encoder_v6/slue")
DESIGN = Path("experiments/encoder_v6/slue_plan.json")
CFG = json.loads(DESIGN.read_bytes())
INDEX = ROOT / "index.json"
PACKS = ROOT / "acoustics"
STAGING = ROOT / "staging"


def download():
    for repo, revision, mapping, folder in [
        (CFG["source"], CFG["revision"], CFG["files"], ROOT),
        (
            CFG["text"]["repo"],
            CFG["text"]["revision"],
            CFG["text"]["artifacts"],
            ROOT / "text",
        ),
        (
            CFG["asr"]["repo"],
            CFG["asr"]["revision"],
            CFG["asr"]["artifacts"],
            ROOT / "whisper",
        ),
    ]:
        folder.mkdir(exist_ok=True, parents=True)
        for name, tag in mapping.items():
            path = folder / Path(name).name
            if path.exists() and digest(path) == tag:
                continue
            tmp = path.with_suffix(".partial")
            head = "datasets/" if folder == ROOT else ""
            endpoint = "onnx/" + name if name.endswith(".onnx") else name
            url = f"https://huggingface.co/{head}{repo}/resolve/{revision}/{endpoint}"
            with urlopen(url, timeout=20) as stream, tmp.open("wb") as handle:
                shutil.copyfileobj(stream, handle)
            if digest(tmp) != tag:
                raise ValueError(f"Wrong artifact checksum for {name}")
            tmp.replace(path)


def key(name):
    if not re.fullmatch(r"id[0-9]+_[A-Za-z0-9_-]+_[0-9]+", name):
        raise ValueError("Invalid interview key")
    return name.split("_", 1)[0], name.rsplit("_", 1)[0]


def check_index(names, n):
    if len(names) != n or len(set(names)) != n:
        raise ValueError("Missing or repeated interview")
    return [key(name) for name in names]


def pcm(blob):
    import soundfile as sf

    x, sr = sf.read(io.BytesIO(blob), dtype="float32")
    if sr != CFG["rate"] or x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected mono 16 kHz speech")
    return x


def audio(shard):
    buf = memoryview(shard["flac"])
    limits = np.r_[0, np.cumsum(shard["bytes"])]
    if limits[-1] != len(buf) or np.any(np.diff(limits) <= 0):
        raise ValueError("Invalid audio lengths")
    for lo, hi, n in zip(limits[:-1], limits[1:], shard["samples"], strict=True):
        x = pcm(buf[lo:hi])
        if n != len(x):
            raise ValueError("Audio timing changed")
        yield x


def prepare(records, path, source, extract):
    if any(set(r) != {"audio", "file"} for r in records):
        raise ValueError("Only audio and keys allowed")
    names = [r["file"] for r in records]
    check_index(names, len(records))
    inputs = {**source, "names": names}
    if not cached(path, inputs):
        data = [r["audio"]["bytes"] for r in records]
        frames, samples, ticks = [], [], []
        for blob in data:
            x = pcm(blob)
            samples.append(len(x))
            block = np.pad(x, (0, -len(x) % CFG["tick"]))
            h = extract(block)[0]
            if h.shape != (len(block) // 320, 42):
                raise ValueError("Frame shape changed")
            frames.append(h.astype(np.float16))
            ticks.append(len(block) // CFG["tick"])
        save(
            path,
            inputs,
            {
                "x": np.concatenate(frames),
                "samples": np.array(samples),
                "flac": np.frombuffer(b"".join(data), dtype=np.uint8),
                "bytes": np.array(list(map(len, data))),
                "ticks": np.array(ticks),
            },
        )
    with np.load(path) as z:
        return {
            "names": names,
            "file": path.name,
            "clips": len(records),
            "sha": digest(path),
            "samples": int(z["samples"].sum()),
            "ticks": int(z["ticks"].sum()),
        }


def archives():
    for full, expected in CFG["files"].items():
        path = ROOT / Path(full).name
        if digest(path) != expected:
            raise ValueError("Interview data has changed")
        yield path, expected


def load_index():
    doc = json.loads(INDEX.read_bytes())
    if doc["design"] != digest(DESIGN) or doc["preparation"] != digest(Path(__file__)):
        raise ValueError("Preparation differs from the registered partition")
    check_index([key for s in doc["shards"] for key in s["names"]], CFG["clips"])
    for i, s in enumerate(doc["shards"]):
        if s["file"] != f"part_{i:03}.npz" or digest(PACKS / s["file"]) != s["sha"]:
            raise ValueError("Changed interview shard")
    return doc


def blocks(archive, size):
    rows = []
    for group in range(archive.num_row_groups):
        table = archive.read_row_group(
            group, columns=["file", "audio"], use_threads=False
        )
        for name, value in zip(
            table.column("file"), table.column("audio"), strict=True
        ):
            blob = memoryview(value["bytes"].as_buffer()).cast("B")
            rows.append({"file": name.as_py(), "audio": {"bytes": blob}})
        while len(rows) >= size:
            yield rows[:size]
            del rows[:size]
    if rows:
        yield rows


def stage(path, records, source):
    if any(set(r) != {"audio", "file"} for r in records):
        raise ValueError("Audio and keys only")
    names = [r["file"] for r in records]
    check_index(names, len(records))
    meta = {
        "names": names,
        "archive": source,
        "design": digest(DESIGN),
        "preparation": digest(Path(__file__)),
    }
    if not cached(path, meta):
        blobs = [r["audio"]["bytes"] for r in records]
        save(
            path,
            meta,
            {
                "flac": np.frombuffer(b"".join(blobs), dtype=np.uint8),
                "bytes": np.array(list(map(len, blobs))),
            },
        )
    return meta


def unstage(path, meta):
    if not cached(path, meta):
        raise ValueError("Unverified interview audio")
    with np.load(path) as z:
        data = memoryview(z["flac"])
        limits = np.r_[0, np.cumsum(z["bytes"])]
    if limits[-1] != len(data) or np.any(np.diff(limits) <= 0):
        raise ValueError("Clip offsets changed")
    return [
        {"file": key, "audio": {"bytes": data[a:b]}}
        for key, a, b in zip(meta["names"], limits[:-1], limits[1:], strict=True)
    ]


def unpack():
    import pyarrow.parquet as pq

    items = []
    for path, source in archives():
        with pq.ParquetFile(path, pre_buffer=False) as archive:
            for batch in blocks(archive, CFG["chunk_size"]):
                items.append(
                    stage(STAGING / f"part_{len(items):03}.npz", batch, source)
                )
    check_index([k for item in items for k in item["names"]], CFG["clips"])
    (STAGING / "input.json").write_text(json.dumps(items) + "\n")
    print("prepared", len(items), "shards")


def pack():
    import torch

    from adaptive_s2s import causal_prosody as cp

    torch.set_num_threads(1)
    doc = {
        "design": digest(DESIGN),
        "preparation": digest(Path(__file__)),
        "frontend": digest(Path(cp.__file__)),
    }
    shards = []
    items = json.loads((STAGING / "input.json").read_bytes())
    if list(dict.fromkeys(m["archive"] for m in items)) != list(CFG["files"].values()):
        raise ValueError("Changed archive order")
    for i, meta in enumerate(items):
        if meta["preparation"] != doc["preparation"] or meta["design"] != doc["design"]:
            raise ValueError("Run unpack with the registered frontend")
        chunk = PACKS / f"part_{i:03}.npz"
        item = prepare(
            unstage(STAGING / chunk.name, meta),
            chunk,
            doc | {"archive": meta["archive"]},
            cp.extract_causal_frames,
        )
        shards.append(item)
        print(chunk.name, item["clips"], flush=True)
    groups = check_index([key for s in shards for key in s["names"]], CFG["clips"])
    summary = {
        "speakers": len({s for s, _ in groups}),
        "recordings": len({r for _, r in groups}),
        "clips": len(groups),
        "seconds": sum(s["samples"] for s in shards) / CFG["rate"],
        "ticks": sum(s["ticks"] for s in shards),
    }
    data = (
        json.dumps(doc | {"summary": summary, "shards": shards}, allow_nan=False) + "\n"
    )
    if INDEX.exists() and INDEX.read_text() != data:
        raise ValueError("A different input manifest exists")
    INDEX.write_text(data)
    print(summary, digest(INDEX))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["download", "unpack", "pack"])
    opts = parser.parse_args()
    if opts.action == "download":
        download()
    elif opts.action == "unpack":
        unpack()
    else:
        pack()
