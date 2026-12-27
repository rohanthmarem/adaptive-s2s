import argparse
import hashlib

import numpy as np

from scripts import v6_delivery_data as data
from scripts import v6_delivery_source as src
from scripts import v6_prosem as ps
from scripts.v6_prosem_audio import publish

FILES = (
    "scripts/v6_delivery_features.py",
    "scripts/v6_language_features.py",
    "src/adaptive_s2s/causal_prosody.py",
)
STEP = src.SPEC["audio"]["window"]


def part_path(part):
    if part not in src.PARTS:
        raise ValueError("Unknown split")
    return data.ROOT / "frames" / (part + ".npz")


def retain(pairs, hashes, part):
    selected = set(hashes)
    eligible = {x["audio_sha256"] for pair in pairs for x in pair}
    if (
        len(selected) != len(hashes)
        or not selected.issubset(eligible)
        or part not in src.PARTS
        or (part != "train" and selected != eligible)
    ):
        raise ValueError("Corrupt or incomplete acoustic inventory")
    complete = [pair for pair in pairs if all(x["audio_sha256"] in selected for x in pair)]
    if not complete:
        raise ValueError("No complete audio pair")
    return complete, len(selected) - 2 * len(complete)


def batch_frames(raw, frame):
    ticks = len(raw) // STEP
    if not ticks:
        raise ValueError("Subtick audio")
    values = frame(raw[: ticks * STEP])[0]
    if (
        values.shape != (ticks * 4, 42)
        or values.dtype != np.float32
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid causal frames")
    return values


def measure(lookup, samples, decode, frame):
    output = {}
    for sha, blob in samples:
        if sha not in lookup or sha in output:
            raise ValueError("Unknown or repeated waveform")
        descriptor = {
            k: lookup[sha][k] for k in ("duration_seconds", "sample_rate", "audio_sha256")
        }
        output[sha] = batch_frames(decode(descriptor, blob), frame)
    return output


def shards(part):
    import pyarrow.parquet as pq

    for item in src.chosen():
        if item["split"] != part:
            continue
        path = src.ROOT / item["path"]
        src.verify_file(path, item)
        with pq.ParquetFile(path, pre_buffer=False, buffer_size=65536) as source:
            if source.metadata.num_rows != item["examples"]:
                raise ValueError("Unexpected physical row count")
            for batch in source.iter_batches(
                batch_size=8, columns=["audio_sha256", "audio"], use_threads=False
            ):
                for row in batch.to_pylist():
                    yield row["audio_sha256"], row["audio"]["bytes"]


def order(pairs):
    h = hashlib.sha256()
    for a, b in pairs:
        for row in (a, b):
            h.update(bytes.fromhex(row["audio_sha256"]))
    return h.hexdigest()


def align(roster, meta):
    indices = meta.get("positions", list(range(len(roster))))
    if (
        not indices
        or indices != sorted(set(indices))
        or indices[0] < 0
        or indices[-1] >= len(roster)
    ):
        raise ValueError("Out-of-range or repeated audio pairs")
    rows = [roster[i] for i in indices]
    if len(rows) != meta["pairs"] or order(rows) != meta["order"]:
        raise ValueError("Acoustic row order changed")
    return rows


def store(path, roster, bank, unpaired):
    frames = [bank[row["audio_sha256"]] for pair in roster for row in pair]
    ticks = np.asarray([len(x) // 4 for x in frames], np.int32)
    sha = publish(path, {"frames": np.concatenate(frames), "ticks": ticks})
    return {
        "sha256": sha,
        "order": order(roster),
        "pairs": len(roster),
        "unpaired": unpaired,
        "ticks": int(ticks.sum()),
        "longest": int(ticks.max()),
    }


def load_raw(path, meta):
    if ps.digest(path) != meta["sha256"]:
        raise ValueError("Changed audio features")
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != {"ticks", "frames"}:
            raise ValueError("Only durations and acoustic features are allowed")
        ticks, frames = arrays["ticks"], arrays["frames"]
    if (
        ticks.shape != (2 * meta["pairs"],)
        or ticks.dtype != np.int32
        or ticks.min() < 1
        or ticks.max() != meta["longest"]
        or ticks.sum() != meta["ticks"]
        or frames.shape != (4 * meta["ticks"], 42)
        or frames.dtype != np.float32
        or not np.isfinite(frames).all()
    ):
        raise ValueError("Invalid acoustic input")
    return {"ticks": ticks, "frames": frames}


def extract(part):
    from adaptive_s2s.causal_prosody import extract_causal_frames

    if part == "test":
        data.read("probes")
        data.read("tables")
    if part not in src.PARTS:
        raise ValueError("Unknown split")
    roster = src.pairs(src.read_index(), src.DATA["totals"])[part]
    lookup = {x["audio_sha256"]: x for pair in roster for x in pair}
    result = measure(lookup, shards(part), src.decode, extract_causal_frames)
    chosen, unpaired = retain(roster, list(result), part)
    record = store(part_path(part), chosen, result, unpaired)
    if part == "train":
        record["positions"] = [
            i for i, pair in enumerate(roster) if all(x["audio_sha256"] in result for x in pair)
        ]
    align(roster, record)
    print(part, len(result), len(chosen), unpaired, record["ticks"], flush=True)
    return record


def dependencies():
    return data.dependencies() | data.pins(FILES)


def package(stage):
    held = stage == "test"
    parts = ["test"] if held else data.PARTS
    locks = ["probes", "tables"] if held else ["language"]
    inputs = {name: ps.committed(data.receipt(name)) for name in locks}
    data.seal(
        "acoustics" if held else "frames",
        {
            "dependencies": dependencies(),
            "sources": inputs,
            "panels": {part: extract(part) for part in parts},
        },
    )


def panel(part):
    held = part == "test"
    record = data.read("acoustics" if held else "frames")
    locks = ["probes", "tables"] if held else ["language"]
    if (
        record["dependencies"] != dependencies()
        or record["sources"] != {name: ps.committed(data.receipt(name)) for name in locks}
        or set(record["panels"]) != ({"test"} if held else set(data.PARTS))
    ):
        raise ValueError("Stale acoustic panel")
    return record["panels"][part]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["development", "test"])
    package(parser.parse_args().stage)
