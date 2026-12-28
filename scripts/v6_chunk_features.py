from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from scripts import run_v6_chunk as job
from scripts import v6_chunk_runtime as runtime
from scripts import v6_italian_data as italy
from scripts import v6_reference_vectors as src
from scripts.v6_cache import cached, digest, save
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

BRANCHES = ("converted", "adapted")
ARMS = (*BRANCHES, "converted_fused", "adapted_fused")
DOMAINS = ("cremad", "ravdess", "italian")
DEV = "development"
FIT = job.PLAN.with_name("chunk_listener_fit.json")
PRED = job.PLAN.with_name("chunk_listener_predictions.json")
OUT = job.PLAN.with_name("chunk_listener_test.json")
ROOT = job.ROOT / "listener_slices"
STEM_TICKS = 64
BLOCK = 128
BATCH = 8


def require_split(split, build):
    if split == DEV:
        if build and FIT.exists():
            raise ValueError("Frozen development features")
    elif split in DOMAINS:
        if not FIT.is_file() or set(committed(FIT).get("heads", {})) != set(ARMS):
            raise ValueError("Commit the complete development selection first")
        if build and PRED.exists():
            raise ValueError("Sealed evaluation")
    else:
        raise ValueError("Unexpected split")


def block(path, metadata, build):
    if build and not path.exists() and not path.with_suffix(".json").exists():
        return None
    if not cached(path, metadata):
        raise ValueError(f"Missing or changed acoustic block {path}")
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def valid_ticks(ticks):
    if (
        ticks.ndim != 1
        or ticks.dtype.kind not in "iu"
        or not len(ticks)
        or not 0 < ticks.min() <= ticks.max() <= 512
    ):
        raise ValueError("Invalid tick lengths")
    return ticks.astype(np.int64)


def sequences(x, ticks):
    frames = valid_ticks(ticks) * 4
    if x.shape != (int(frames.sum()), 512) or x.dtype != np.float16 or not np.isfinite(x).all():
        raise ValueError("Expected unpadded finite convolution features")
    return np.split(x, frames.cumsum()[:-1])


def ordered(ticks, batch):
    order = valid_ticks(ticks).argsort(kind="stable")
    if not 0 < batch <= BATCH:
        raise ValueError("Unknown batch width")
    start = 0
    while start < len(order):
        stop = start + 1
        while (
            stop < len(order)
            and stop - start < batch
            and (stop + 1 - start) * int(ticks[order[stop]]) ** 2 <= BATCH * 64**2
        ):
            stop += 1
        yield order[start:stop]
        start = stop


def stem_features(stem, x):
    limit = 1280 * (STEM_TICKS // len(x))
    chunks = x.split(limit, dim=1)
    output, state = stem.features(chunks[0])
    if len(chunks) == 1:
        return output
    pieces = [output]
    for chunk in chunks[1:]:
        output, state = stem.features(chunk, state)
        pieces.append(output)
    return torch.cat(pieces, dim=1)


@torch.inference_mode()
def convolve(waves, ticks, stem, device, batch=BATCH):
    if len(waves) != len(ticks) or any(
        wave.shape != (int(n) * 1280,) or wave.dtype != np.float32 or not np.isfinite(wave).all()
        for wave, n in zip(waves, ticks, strict=True)
    ):
        raise ValueError("Incomplete or invalid audio")
    pieces = [None] * len(ticks)
    for ids in ordered(ticks, batch):
        x = pad_sequence([torch.from_numpy(waves[i]) for i in ids], batch_first=True).to(device)
        features = stem_features(stem, x)
        if features.shape != (len(ids), x.size(1) // 320, 512):
            raise ValueError("Speech stem frame count changed")
        arr = features.cpu().float().numpy()
        for i, row in zip(ids, arr, strict=True):
            pieces[i] = row[: int(ticks[i]) * 4].astype(np.float16)
    return np.concatenate(pieces)


@torch.inference_mode()
def embeddings(pieces, encoder, device, batch=BATCH):
    lengths = np.array([len(p) for p in pieces], np.int64)
    if any(
        n % 4 or p.shape != (n, 512) or p.dtype != np.float16 or not np.isfinite(p).all()
        for p, n in zip(pieces, lengths, strict=True)
    ):
        raise ValueError("Corrupt acoustic input")
    pooled = np.empty((len(lengths), 1536), np.float32)
    for ids in ordered(lengths // 4, batch):
        frames = pad_sequence(
            [torch.from_numpy(pieces[i].astype(np.float32)) for i in ids], batch_first=True
        ).to(device)
        valid = torch.from_numpy(lengths[ids])
        taps = encoder(frames, valid.to(device))
        if len(taps) != 3 or taps[-1].shape != (*frames.shape[:2], 768):
            raise ValueError("Changed context shape")
        states = taps[-1].cpu()
        if states.dtype != torch.float32 or not torch.isfinite(states).all():
            raise ValueError("Invalid acoustic activation")
        mask = torch.arange(states.size(1))[None, :] < valid[:, None]
        pooled[ids] = src.features.pool(states[mask].numpy(), lengths[ids])
    return pooled


def align_english(rows, ids, ticks, training):
    included = [r for r in rows if r["fold"] >= 0]
    if (
        not np.array_equal([r["id"] for r in included], ids)
        or not np.array_equal([r["n_ticks"] for r in included], ticks)
        or not np.array_equal([r["fold"] < 4 for r in included], training)
    ):
        raise ValueError("English development order differs from the training bank")


def english_development(rows, cfg, manifest, raw):
    inputs = cfg["data"]
    source = Path(inputs["source"])
    receipt = Path(inputs["manifest"])
    if digest(source) != manifest["source"] or digest(receipt) != manifest["manifest"]:
        raise ValueError("Convolution bank no longer matches training")
    x = np.load(source, mmap_mode="r", allow_pickle=False)
    index = json.loads(receipt.read_bytes())
    job.selection(rows, index, x, cfg["base"]["sha"])
    n = index["processed"]
    counts = raw["ticks"][:n]
    training = raw["train"][:n]
    src.growth.data.require_inputs()
    with np.load(src.growth.data.DEV, allow_pickle=False) as z:
        align_english(rows, z["ids"], counts, training)
        if z["ids"].tolist() != index["ids"] or not np.array_equal(counts, z["ticks"]):
            raise ValueError("Incorrect ordering of the stem outputs")
    offsets = np.r_[0, valid_ticks(counts).cumsum() * 4]

    def load(lo, hi):
        return x[offsets[lo] : offsets[hi]]

    return index["ids"], counts, load


def english_test(rows, split, ticks):
    from scripts.e2v_features import ROOT as teacher
    from scripts.train_causal_v4 import _load_audio_16k

    with np.load(teacher / "affect.npz", allow_pickle=False) as z:
        if not np.array_equal(z["ids"], [json.dumps(r["path"]) for r in rows]):
            raise ValueError("Teacher PCM order changed")
        hashes = z["hashes"]
    selected = [
        (r, h)
        for r, h in zip(rows, hashes, strict=True)
        if r["fold"] == -1 and r["corpus"] == split
    ]
    if not np.array_equal(ticks, [r["n_ticks"] for r, _ in selected]):
        raise ValueError("Held tick boundaries changed")

    def load(lo, hi):
        waves = []
        for row, target in selected[lo:hi]:
            wave = _load_audio_16k(Path(row["path"]))
            if src.array_hash(wave) != target:
                raise ValueError("English PCM differs from reference")
            waves.append(wave[: 1280 * row["n_ticks"]])
        return waves

    return [r["id"] for r, _ in selected], ticks, load


def italian_data(z, raw, start=None):
    names = italy.order(z)
    if start is None:
        selected = src.inputs.italian_files(z, names)
        ticks = raw["ticks"]
    else:
        records = {
            name: src.growth.table.table(z, "split/" + name) for name in ("train", "dev", "test")
        }
        selected, train, _ = src.growth.assign(names, records)
        ticks = raw["ticks"][start:]
        if not np.array_equal(train, raw["train"][start:]):
            raise ValueError("Italian training partition changed")
    if len(selected) != len(ticks):
        raise ValueError("Italian duration inventory changed")

    def load(lo, hi):
        return [italy.decode(z.read(italy.PREFIX + k))[0] for k in selected[lo:hi]]

    return selected, ticks, load


@contextmanager
def panel(split):
    require_split(split, False)
    cfg = job.design()
    manifest = committed(job.INPUTS)
    if digest(job.META) != manifest["split"]:
        raise ValueError("Split inventory changed")
    rows = json.loads(job.META.read_bytes())
    if split == DEV:
        raw = src.development()
        english = english_development(rows, cfg, manifest, raw)
        with italy.archive() as z:
            italian = italian_data(z, raw, len(english[0]))
            yield [(True, english), (False, italian)]
    else:
        inventory = committed(src.inputs.LOCK)
        raw = src.inputs.load(split, inventory)

        def check_order(data):
            if italy.key(data[0]) != inventory[split]["inputs"]["rows"]:
                raise ValueError("Held order changed")
            return [(False, data)]

        if split == "italian":
            with italy.archive() as z:
                yield check_order(italian_data(z, raw))
        else:
            yield check_order(english_test(rows, split, raw["ticks"]))


def signature(split):
    require_split(split, False)
    cfg = job.design()
    if list(DOMAINS) != cfg["listener"]["domains"] or not committed(runtime.check.AFTER)["passed"]:
        raise ValueError("Missing adapted encoder equivalence verification")
    return {
        "split": split,
        "bank": sha(Path("scripts/v6_chunk_features.py")),
        "base": sha(job.INPUTS),
        "network": sha(job.PLAN),
        "adaptation": sha(job.FIT),
        "after": sha(runtime.check.AFTER),
        "loader": sha(Path("scripts/v6_chunk_runtime.py")),
        "reference": sha(src.LOCK if split == DEV else src.inputs.LOCK),
        "selected": None if split == DEV else sha(FIT),
        "batch": BATCH,
        "max_stem_ticks": STEM_TICKS,
        "block": BLOCK,
        "library": str(torch.__version__),
    }


def validate_vectors(values, n):
    if values.shape != (n, 1536) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError("Incomplete pooled features")
    return values


def branch_path(branch, split):
    if branch not in BRANCHES or split not in (DEV, *DOMAINS):
        raise ValueError("Unknown waveform bank")
    return ROOT / split / (branch + ".npz")


def load_vectors(branch, split):
    path = branch_path(branch, split)
    identity = signature(split) | {"branch": branch}
    meta = json.loads(path.with_suffix(".json").read_bytes())["inputs"]
    if (
        set(meta) != set(identity) | {"device", "blocks"}
        or any(meta[k] != v for k, v in identity.items())
        or meta["device"] not in ("cpu", "mps")
        or not meta["blocks"]
    ):
        raise ValueError("Unexpected pooled feature identity")
    records = block(path, meta, False)
    n = src.SET["train"] + src.SET["dev"] if split == DEV else src.inputs.COUNTS[split]
    return validate_vectors(records["values"], n), meta["device"]


def phase(model, split, branch, device, identity, start, seconds):
    vectors = []
    hashes = []
    with panel(split) as groups:
        for group, (ready, (ids, ticks, load)) in enumerate(groups):
            if len(ids) != len(ticks) or len(ids) != len(set(ids)):
                raise ValueError("Incomplete or ambiguous acoustic sequence")
            for lo in range(0, len(ticks), BLOCK):
                if seconds and time.monotonic() - start >= seconds:
                    print("paused", group, lo, flush=True)
                    return None
                hi = min(len(ticks), lo + BLOCK)
                key = f"{group}.{lo:05d}"
                local = ticks[lo:hi]
                item = identity | {
                    "start": lo,
                    "n": len(local),
                    "group": group,
                    "ids": italy.key(ids[lo:hi]),
                    "ticks": src.array_hash(local),
                }
                dest = ROOT / split / "parts" / branch / (key + ".npz")
                meta = item | {"branch": branch}
                loaded = block(dest, meta, True)
                if loaded is None:
                    if ready:
                        frames = load(lo, hi)
                    else:
                        cache = dest.parent.parent / "stem" / (key + ".npz")
                        previous = block(cache, item, True)
                        if previous is None:
                            frames = convolve(load(lo, hi), local, model.stem, device)
                            save(cache, item, {"features": frames})
                        else:
                            frames = previous["features"]
                    values = embeddings(sequences(frames, local), model.context, device)
                    loaded = {
                        "values": values,
                        "hash": np.frombuffer(
                            bytes.fromhex(src.array_hash(frames)), dtype=np.uint8
                        ),
                    }
                    save(dest, meta, loaded)
                    print(
                        split,
                        branch,
                        group,
                        hi,
                        len(ticks),
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
                vectors.append(validate_vectors(loaded["values"], len(local)))
                hashes.append({"sha": digest(dest), "frames": loaded["hash"].tobytes().hex()})
                if device == "mps":
                    torch.mps.empty_cache()
    return np.concatenate(vectors), hashes


def extract(branch, split, device, seconds):
    start = time.monotonic()
    require_split(split, True)
    stamp = signature(split) | {"device": device}
    if seconds is not None and seconds <= 0:
        raise ValueError("Nonpositive time limit")
    path = branch_path(branch, split)
    if path.exists() or path.with_suffix(".json").exists():
        raise ValueError("This bank already exists")
    if device == "mps":
        require_device(branch, device)
        torch.mps.set_per_process_memory_fraction(0.1)
    model = runtime.build(branch == "adapted").to(device)
    result = phase(model, split, branch, device, stamp, start, seconds)
    if result is None:
        return
    values, hashes = result
    require_split(split, True)
    if stamp != signature(split) | {"device": device}:
        raise ValueError("Feature inputs changed during capture")
    meta = stamp | {"branch": branch, "blocks": hashes}
    save(path, meta, {"values": values})
    actual, stored = load_vectors(branch, split)
    if device != stored or not np.array_equal(values, actual):
        raise ValueError("Invalid pooled bank after reload")
    print(
        "sealed",
        branch,
        split,
        values.shape,
        digest(path),
        round(time.monotonic() - start, 2),
        flush=True,
    )


def compare_inputs(split):
    records = []
    for branch in BRANCHES:
        path = branch_path(branch, split)
        meta = json.loads(path.with_suffix(".json").read_bytes())["inputs"]
        records.append((meta["device"], [row["frames"] for row in meta["blocks"]]))
    if records[0] != records[1]:
        raise ValueError("The two acoustic encoders used different input features")
    return records[0][0]


def proof(branch, device):
    return {
        "encoder": branch,
        "device": device,
        "runtime": sha(Path("scripts/v6_chunk_runtime.py")),
        "features": sha(Path("scripts/v6_chunk_features.py")),
        "adapter": sha(job.FIT),
        "parity": sha(runtime.check.AFTER),
        "torch": str(torch.__version__),
        "max_error": job.design()["network"]["parity"]["fp32_chunk_error"],
    }


def require_device(branch, device):
    expected = proof(branch, device)
    path = ROOT / f"{branch}.{device}.json"
    data = json.loads(path.read_bytes())
    for name in ("stem", "representation", "padded", "split"):
        if not 0 <= data["errors"][name] < expected["max_error"]:
            raise ValueError("Device did not satisfy the reference precision check")
    if data["inputs"] != expected:
        raise ValueError("Unverified device registration")


@torch.inference_mode()
def difference(first, second):
    if first.shape != second.shape or not torch.isfinite(second).all():
        raise ValueError("Mismatched or nonfinite probe")
    return float((first - second).abs().max())


def benchmark(branch, device):
    meta = proof(branch, device)
    model = runtime.build(branch == "adapted")
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(0.1)
    g = torch.Generator().manual_seed(57579)
    n = torch.tensor([36, 2, 28, 5, 34, 1, 10, 35], dtype=torch.long)
    x = torch.randn(len(n), int(n.max()) * 1280, generator=g) * 0.03
    with torch.inference_mode():
        h = model.stem.features(x)[0]
        inputs = h.half().float()
        target = model.context(inputs, n * 4)[-1]
        model.to(device)
        lengths = n.to(device) * 4
        pcm = x.to(device)
        raw = inputs.to(device)
        stem = stem_features(model.stem, pcm).cpu()
        full = model.context(raw, lengths)[-1].cpu()
        independent = model.context(raw[1:2, :8])[-1].cpu()
        alone = model.context(raw[:1])[-1].cpu()
        errors = {
            "stem": difference(h, stem),
            "representation": difference(target, full),
            "padded": difference(target[1:2, :8], independent),
            "split": difference(target[:1], alone),
        }
        begin = time.perf_counter()
        for _ in range(4):
            model.context(raw, lengths)[-1].cpu()
        elapsed = time.perf_counter() - begin
    result = {
        "errors": errors,
        "clips": 4 * len(n),
        "frames": int(n.sum()) * 16,
        "seconds": elapsed,
        "inputs": meta,
    }
    if device == "mps":
        result["driver_bytes"] = torch.mps.driver_allocated_memory()
    print(result, flush=True)
    path = ROOT / f"{branch}.{device}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    runtime.write_once(path, result)
    require_device(branch, device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("branch", choices=BRANCHES)
    cli.add_argument("split", choices=("probe", DEV, *DOMAINS))
    cli.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    cli.add_argument("--seconds", type=int)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.split == "probe":
        benchmark(args.branch, args.device)
    else:
        extract(args.branch, args.split, args.device, args.seconds)
