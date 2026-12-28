from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from adaptive_s2s import speaker_views as sv
from scripts import v6_context_pool as pool
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

bank = pool.bank
src = bank.src
prior = pool.previous
sha = prior.sha
ROOT = pool.ROOT.parent / "listener_attention"
SPEC = pool.SPEC.with_name("listener_attention_plan.json")
INPUTS = SPEC.with_name("listener_attention_inputs.json")
FIT = SPEC.with_name("listener_attention_fit.json")
PRED = SPEC.with_name("listener_attention_predictions.json")
OUT = SPEC.with_name("listener_attention_test.json")
PLAN = json.loads(SPEC.read_bytes())
DEV = pool.DEV
NAMES = ("small", "wide", "wave")


def require(split, build):
    if split not in (DEV, *bank.DOMAINS):
        raise ValueError("Unknown listener split")
    if split != DEV:
        if not FIT.exists():
            raise ValueError("Commit every fit before target extraction")
        committed(FIT)
    if build and (INPUTS if split == DEV else PRED).exists():
        raise ValueError("The requested panel is sealed")
    if committed(SPEC) != PLAN or PLAN["frames"]["rank"] != 64 or PLAN["frames"]["power"] != 0.25:
        raise ValueError("Changed projection protocol")


def half(x):
    if (
        x.ndim != 2
        or not x.size
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or np.abs(x).max() > np.finfo(np.float16).max
    ):
        raise ValueError("Nonfinite, empty or out of range states")
    return x.astype(np.float16)


def sample_ids(ticks):
    n = bank.valid_ticks(ticks)
    return (n.cumsum() - n)[:, None] + ((n - 1)[:, None] * np.arange(4)) // 3


def fit_basis(values, ticks, train, rank):
    if (
        train.shape != ticks.shape
        or train.dtype.kind != "b"
        or values.ndim != 2
        or values.dtype != np.float16
        or int(ticks.sum()) != len(values)
    ):
        raise ValueError("Inconsistent projection input")
    select_rows = sample_ids(ticks)[train].reshape(-1)
    samples = values[select_rows].astype(np.float32)
    return sv.fit_projection(samples, np.ones(len(samples), bool), rank)


def project(values, basis, block=4096):
    if values.ndim != 2 or values.dtype != np.float16 or not len(values) or block <= 0:
        raise ValueError("Expected cached frame vectors")
    result = np.empty((len(values), len(basis.variance)), np.float32)
    for lo in range(0, len(values), block):
        span = slice(lo, lo + block)
        result[span] = sv.project(basis, values[span].astype(np.float32), 0.25)
    return result


def select(values, arm):
    if (
        arm not in PLAN["arms"]
        or values.ndim != 2
        or not len(values)
        or values.shape[1] != 192
        or values.dtype != np.float32
        or not np.isfinite(values).all()
    ):
        raise ValueError("Unknown treatment or malformed view inventory")
    parts = dict(zip(NAMES, np.split(values, 3, axis=1), strict=True))
    return np.concatenate([parts[k] for k in PLAN["arms"][arm][:-1]], axis=1)


def collect(pieces, ticks, expected, rate, width, batches, encode):
    counts = bank.valid_ticks(ticks)
    if (
        len(pieces) != len(ticks)
        or expected.shape != (len(ticks), width * 2)
        or expected.dtype != np.float32
    ):
        raise ValueError("Different row geometry")
    result = np.empty((counts.sum(), width), np.float16)
    starts = counts.cumsum() - counts
    filled = np.zeros(len(ticks), np.int64)
    for ids in batches:
        lengths = counts[ids] * rate
        x = pad_sequence(
            [torch.as_tensor(pieces[i], dtype=torch.float32) for i in ids], batch_first=True
        )
        valid = torch.from_numpy(lengths)
        hidden = encode(x, valid)
        if hidden.shape != (len(ids), int(valid.max()), width) or hidden.dtype != torch.float32:
            raise ValueError("Unexpected causal encoder output")
        mask = torch.arange(hidden.size(1))[None, :] < valid[:, None]
        states = hidden[mask].numpy()
        if not np.array_equal(src.features.pool(states, lengths), expected[ids]):
            raise ValueError("Previously pooled representations differ")
        compressed = half(states.reshape(-1, rate, width).mean(1))
        offset = 0
        for i in ids:
            n = counts[i]
            result[starts[i] : starts[i] + n] = compressed[offset : offset + n]
            offset += n
            filled[i] += 1
        if offset != len(compressed):
            raise ValueError("Incomplete batch")
    if np.any(filled != 1):
        raise ValueError("Missing or repeated speech rows")
    return result


@torch.inference_mode()
def collect_pair(model, features, ticks, expected):
    lengths = bank.valid_ticks(ticks)
    if (
        features.shape != (int(lengths.sum()) * 4, 42)
        or features.dtype != np.float32
        or not np.isfinite(features).all()
    ):
        raise ValueError("Changed source frames")
    rows = np.split(features, lengths.cumsum()[:-1] * 4)
    order = lengths.argsort(kind="stable")
    return collect(
        rows,
        ticks,
        expected,
        1,
        640,
        (order[i : i + 16] for i in range(0, len(order), 16)),
        lambda x, n: model.encode(x)[0],
    )


@torch.inference_mode()
def collect_wave(model, frames, ticks, expected):
    rows = bank.sequences(frames, ticks)
    return collect(
        rows, ticks, expected, 4, 768, bank.ordered(ticks, bank.BATCH), lambda x, n: model(x, n)[-1]
    )


def raw_panel(split, frames=False):
    if split == DEV:
        return src.development(frames)
    raw = src.inputs.load(split, committed(src.inputs.LOCK))
    if not frames:
        raw.pop("frames")
    return raw


def identity(split):
    return {
        "plan": sha(SPEC),
        "source": pool.pinned(split),
        "extractor": sha(Path(__file__)),
        "projection": sha(Path(sv.__file__)),
        "split": split,
        "fit": None if split == DEV else sha(FIT),
    }


def pair(split, meta, ticks, build):
    path = ROOT / split / "pair.npz"
    saved = bank.block(path, meta, build)
    if saved is None:
        target = prior.vectors("wide_delta", split, False)
        raw = raw_panel(split, True)
        if not np.array_equal(ticks, raw["ticks"]):
            raise ValueError("Changed tick partition")
        values = raw.pop("frames")
        if split == DEV:
            values = src.dequantize(values)
        joined = collect_pair(prior.seal.load_encoder("wide_delta"), values, ticks, target)
        del raw, values, target
        save(path, meta, {"states": joined})
        del joined
        saved = bank.block(path, meta, False)
    return validate(saved, ticks, 640), digest(path)


def validate(saved, ticks, width):
    states = saved["states"]
    if (
        set(saved) != {"states"}
        or states.shape != (int(ticks.sum()), width)
        or states.dtype != np.float16
        or not np.isfinite(states).all()
    ):
        raise ValueError("Unexpected frame cache")
    return states


def wave(split, meta, all_ticks, build, seconds):
    started = time.monotonic()
    blocks, stamp = pool.source_blocks(split)
    final, device = bank.load_vectors("adapted", split)
    if device != "cpu" or len(final) != len(all_ticks):
        raise ValueError("Different source encoder or sample count")
    encoder = None
    files = []
    offset = 0
    pos = 0
    out = np.empty((int(all_ticks.sum()), 768), np.float16)
    with bank.panel(split) as groups:
        for group, (ready, (ids, ticks, load)) in enumerate(groups):
            if (
                len(ids) != len(ticks)
                or len(set(ids)) != len(ids)
                or not np.array_equal(ticks, all_ticks[offset : offset + len(ids)])
            ):
                raise ValueError("Wrong input order or tick counts")
            for lo in range(0, len(ids), bank.BLOCK):
                hi = min(lo + bank.BLOCK, len(ids))
                span = slice(offset, offset + hi - lo)
                block = blocks[len(files)]
                subset = ticks[lo:hi]
                identity = meta | {"offset": offset, "reference": block}
                path = ROOT / split / "wave" / f"{offset:05d}.npz"
                saved = bank.block(path, identity, build)
                if saved is None:
                    if seconds is not None and time.monotonic() - started >= seconds:
                        print("paused", split, offset, flush=True)
                        return None
                    if encoder is None:
                        encoder = bank.runtime.build(True).eval().context
                    source = pool.replay_frames(
                        split, load, ready, stamp, group, ids, ticks, lo, hi, block, final[span]
                    )
                    local = collect_wave(encoder, source, subset, final[span])
                    save(path, identity, {"states": local})
                    saved = bank.block(path, identity, False)
                    print(
                        "checked",
                        split,
                        span.stop,
                        len(ids),
                        round(time.monotonic() - started, 1),
                        flush=True,
                    )
                values = validate(saved, subset, 768)
                out[pos : pos + len(values)] = values
                pos += len(values)
                offset = span.stop
                files.append(digest(path))
    if len(files) != len(blocks) or pos != len(out) or offset != len(final):
        raise ValueError("Incomplete acoustic bank")
    return out, files


def projection_path():
    return ROOT / DEV / "basis.npz"


def fields(name, basis):
    return {f"{name}_{k}": v for k, v in basis._asdict().items()}


def load_bases():
    path = projection_path()
    if not INPUTS.exists() or digest(path) != committed(INPUTS)["basis"]:
        raise ValueError("Mismatched training coordinates")
    with np.load(path, allow_pickle=False) as z:
        return {
            name: sv.Projection(*(z[f"{name}_{k}"] for k in sv.Projection._fields))
            for name in NAMES
        }


def reduce(split, meta, raw, build):
    ticks = raw["ticks"]
    combined = split == DEV
    bases = {} if combined else load_bases()
    inputs = {}
    projected = []
    for branch in ("pair", "wave"):
        if branch == "pair":
            cache, inputs[branch] = pair(split, meta, ticks, False)
            pieces = np.split(cache, 2, axis=1)
            sources = NAMES[:2]
        else:
            cache, inputs[branch] = wave(split, meta, ticks, False, None)
            pieces = [cache]
            sources = NAMES[2:]
        for name, values in zip(sources, pieces, strict=True):
            if combined:
                bases[name] = fit_basis(values, ticks, raw["train"], 64)
            projected.append(project(values, bases[name]))
        del pieces, values, cache
    fingerprint = meta | {"frames": inputs}
    if combined:
        expected = {}
        for name, basis in bases.items():
            expected.update(fields(name, basis))
        path = projection_path()
        saved = bank.block(path, fingerprint, build)
        if saved is None:
            save(path, fingerprint, expected)
            saved = bank.block(path, fingerprint, False)
        if saved.keys() != expected.keys() or any(
            not np.array_equal(saved[k], v) for k, v in expected.items()
        ):
            raise ValueError("Training projection failed to replay")
    contents = {"states": np.concatenate(projected, axis=1), "ticks": ticks}
    key = fingerprint | {"basis": digest(projection_path())}
    out = ROOT / split / "data.npz"
    actual = bank.block(out, key, build)
    if actual is None:
        save(out, key, contents)
        actual = bank.block(out, key, False)
    if actual.keys() != contents.keys() or any(
        not np.array_equal(v, actual[k]) for k, v in contents.items()
    ):
        raise ValueError("Projection replay changed")
    if identity(split) != meta:
        raise ValueError("Source changed while projecting frames")
    return key | {"output": digest(out), "rows": len(ticks), "total": int(ticks.sum())}


def details(split):
    require(split, False)
    meta = identity(split)
    path = ROOT / split / "data.npz"
    marker = json.loads(path.with_suffix(".json").read_bytes())
    key = marker["inputs"]
    if (
        key.keys() != set(meta) | {"frames", "basis"}
        or key["basis"] != digest(projection_path())
        or any(key[k] != v for k, v in meta.items())
    ):
        raise ValueError("Different acoustic inputs")
    if split == DEV:
        record = committed(INPUTS)
        if marker["sha"] != record["output"] or any(key[k] != record[k] for k in key):
            raise ValueError("Different committed development representation")
    else:
        load_bases()
    data = bank.block(path, key, False)
    ticks = bank.valid_ticks(data["ticks"])
    if (
        set(data) != {"states", "ticks"}
        or data["states"].shape != (int(ticks.sum()), 192)
        or data["states"].dtype != np.float32
        or not np.isfinite(data["states"]).all()
        or not np.array_equal(ticks, raw_panel(split)["ticks"])
    ):
        raise ValueError("Unaligned projected features")
    return (
        data["states"],
        ticks,
        key | {"output": marker["sha"], "rows": len(ticks), "total": int(ticks.sum())},
    )


def run(action, split, seconds):
    build = action != "verify"
    require(split, build)
    raw = raw_panel(split)
    meta = identity(split)
    if action == "pair":
        values, stamp = pair(split, meta, raw["ticks"], True)
        print("complete", split, values.shape, stamp)
    elif action == "wave":
        result = wave(split, meta, raw["ticks"], True, seconds)
        if result is not None:
            print("complete", split, result[0].shape, len(result[1]))
    elif action in ("reduce", "verify"):
        record = reduce(split, meta, raw, build)
        if build and split == DEV:
            write_once(INPUTS, record)
        elif action == "verify" and record != details(split)[2]:
            raise ValueError("Different acoustic ledger")
        print("verified", split, record["output"], record["rows"], record["total"])
    else:
        raise ValueError("Unknown acoustic operation")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["pair", "wave", "reduce", "verify"])
    cli.add_argument("split", choices=[DEV, *bank.DOMAINS])
    cli.add_argument("--seconds", type=int)
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.action, args.split, args.seconds)
