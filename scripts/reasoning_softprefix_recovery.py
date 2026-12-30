import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from scripts import reasoning_softprefix_lock as lock

PIN = "4f8ff9af8a9a41f90cc3a8131897fd33b9cd6aa94711a5f0b310db40d67eb48d"
PLAN = lock.RECORDS / "softprefix_recovery.json"
require = lock.require


def identity():
    lock.committed(PLAN, PIN)
    plan = json.loads(PLAN.read_bytes())
    for file, sha in plan["previous"].items():
        lock.committed(Path(file), sha)
    scripts = (
        "scripts/reasoning_softprefix_recovery.py",
        "tests/test_reasoning_softprefix_recovery.py",
    )
    return plan["block_rows"], {path: lock.committed(Path(path)) for path in scripts}


def seal(path, arrays):
    lock.require_local(path)
    require(
        arrays
        and all(
            a.dtype in (np.float32, np.bool_, np.int32, np.int64)
            and a.size
            and np.isfinite(a).all()
            for a in arrays.values()
        ),
        "Invalid numeric prefix",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            source = Path(tmp) / path.name
            with source.open("xb") as f:
                np.savez(f, **arrays)
            os.link(source, path)
    with np.load(path, allow_pickle=False) as previous:
        require(sorted(previous.files) == sorted(arrays), "Different prefix arrays")
        for name, value in arrays.items():
            kept = previous[name]
            require(
                kept.shape == value.shape
                and kept.dtype == value.dtype
                and kept.tobytes() == value.tobytes(),
                "Changed archived prefix",
            )
    return {
        "sha": lock.digest(path),
        "bytes": path.stat().st_size,
        "shape": {k: list(a.shape) for k, a in arrays.items()},
    }


def batch(path, identity, compute):
    lock.require_local(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        arrays, timing = compute()
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp).relative_to(Path.cwd()) / "part"
            file = seal(stage / "batch.npz", arrays)
            record = {"identity": identity, "file": file, "timing": timing}
            lock.write(stage / "receipt.json", record)
            lock.write(stage / "checksum.json", lock.fingerprint(record))
            stage.rename(path)
    for name in ("batch.npz", "receipt.json", "checksum.json"):
        lock.require_local(path / name)
    record = json.loads((path / "receipt.json").read_bytes())
    require(
        json.loads((path / "checksum.json").read_bytes()) == lock.fingerprint(record)
        and record["identity"] == identity,
        "Changed batch receipt or capture source",
    )
    archive = path / "batch.npz"
    require(lock.digest(archive) == record["file"]["sha"], "Changed prefix batch")
    with np.load(archive, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}, record


def include(block, seen):
    valid = block["valid"]
    require(
        valid.ndim == 2
        and valid.dtype == np.bool_
        and valid.any(1).all()
        and not np.any(valid[:, 1:] & ~valid[:, :-1]),
        "Invalid prefix slots",
    )
    for key, width in (("g960", 964), ("g8", 8)):
        values = block[key]
        require(
            values.shape == (*valid.shape, width)
            and values.dtype == np.float32
            and np.isfinite(values).all()
            and not values[~valid].any(),
            "Invalid prefix layout",
        )
        for row, mask in zip(values, valid, strict=True):
            content = row[mask, :960]
            signature = hashlib.sha256(content.tobytes()).digest()
            require(signature not in seen[key], "Duplicate active listener sequence")
            seen[key].add(signature)


def partition(prepare, listener, split, clips, proxy, seen, expected, size, stamp):
    data = prepare.data
    pcm = []
    ticks = []
    for row in clips:
        wave, digest = data.pcm(row)
        pcm.append(digest)
        ticks.append(len(wave) // data.speech.SAMPLES)
    require(
        prepare.cohort.fingerprint(pcm) == expected["pcm_order"]
        and sum(ticks) == expected["total_ticks"]
        and len(proxy) == len(clips),
        "Changed panel, PCM order or length",
    )
    blocks = []
    receipts = []
    for first in range(0, len(clips), size):
        where = slice(first, first + size)
        interval = {
            "pcm_order": prepare.cohort.fingerprint(pcm[where]),
            "total_ticks": sum(ticks[where]),
        }
        binding = interval | {"first": first, "split": split, "source": stamp}

        def compute(where=where, interval=interval):
            return prepare.extract(
                listener,
                split,
                clips[where],
                proxy[where],
                {"g960": set(), "g8": set()},
                interval,
            )

        part = lock.ROOT / "recovery" / split / f"{first:04d}"
        block, record = batch(part, binding, compute)
        include(block, seen)
        valid = proxy[where, ..., -3] > 0
        require(
            np.array_equal(valid, block["valid"])
            and np.max(np.abs(block["g960"][valid, -4:] - proxy[where][valid, -4:]))
            <= 1e-5,
            "Cached clock mismatch",
        )
        receipts.append(record)
        blocks.append(block)
        print(split, min(first + size, len(clips)), "clips", flush=True)
    arrays = {
        k: np.concatenate([b[k] for b in blocks]) for k in ("g960", "g8", "valid")
    }
    seconds = sum(b["timing"]["seconds"] for b in receipts)
    return arrays, {
        "blocks": receipts,
        "clips": len(clips),
        "ticks": sum(ticks),
        "seconds": seconds,
        "slots": int(arrays["valid"].sum()),
        "ms_per_tick": 1000 * seconds / sum(ticks),
        "pcm_order": expected["pcm_order"],
        "clock_max_abs": max(b["timing"]["clock_max_abs"] for b in receipts),
    }


def prepare():
    from scripts import reasoning_softprefix_prepare as original

    size, sources = identity()
    extra, pins = original.registration()
    audit = lock.read("audit")
    refs = lock.references()
    data = original.data
    panels = data.inventory()
    require(not lock.record("inputs").exists(), "Already captured")
    original.verify_listener(refs["wf_stream_test"]["inputs"], extra)
    stamp = lock.fingerprint(
        [
            PIN,
            sources,
            pins,
            lock.committed(lock.record("audit")),
            refs["wf_stream_test"]["inputs"],
        ]
    )
    replay = original.timing.replay
    start = time.monotonic()
    listener = replay.build("gated", replay.reader("gated"))
    load_seconds = time.monotonic() - start
    seen = {"g960": set(), "g8": set()}
    files, results = {}, {}
    for split in ("train", "test"):
        panel = panels[split]
        proxy = data.load_input(f"{split}_proxy.npz", audit["files"])["continued"]
        packed, results[split] = partition(
            original,
            listener,
            split,
            panel["clips"],
            proxy,
            seen,
            refs["reply_inputs"]["inputs"][split],
            size,
            stamp,
        )
        name = f"{split}_features.npz"
        files[name] = seal(data.PACKS / name, packed)
        if split == "test":
            kept = data.load_input("test_language.npz", audit["files"])
            fixed = data.swap_pack(
                packed["g960"], packed["valid"], kept, panel["pairs"]
            )
            files["fixed_swap.npz"] = seal(data.PACKS / "fixed_swap.npz", fixed)
    original.verify_listener(refs["wf_stream_test"]["inputs"], extra)
    require(
        set(files) == set(data.FEATURES)
        and original.registration() == (extra, pins)
        and identity() == (size, sources)
        and lock.read("audit") == audit,
        "Changed preparation",
    )
    return {
        "load_seconds": load_seconds,
        "measured": results,
        "files": files | audit["files"],
        "correction": original.PIN,
        "preparation": pins | sources,
        "recovery": PIN,
    }


def main():
    lock.one_thread()
    import torch

    from scripts import reasoning_softprefix as runner

    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--start", required=True)
    cli.add_argument("--until", required=True)
    cli.add_argument("--blocked", action="append", default=[])
    args = cli.parse_args()
    until = runner.window(args.start, args.until, args.blocked, time.time())
    with lock.host_guard(until):
        runner.pool_status()
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        lock.publish("inputs", prepare())
        print("peak host MiB", round(lock.peak() / 1024**2, 2), flush=True)


if __name__ == "__main__":
    main()
