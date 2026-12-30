from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from adaptive_s2s import moment_ticks
from adaptive_s2s import speaker_views as sv
from scripts import v6_gated_pool as pool
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

SPEC = pool.SPEC.with_name("moment_attention_plan.json")
PLAN = json.loads(SPEC.read_bytes())
CFG = PLAN["capture"]
ROOT = Path("out/encoder_v6/moment_attention")
FIT = SPEC.with_name("moment_attention_fit.json")
SPLITS = (pool.DEV, *pool.audio.DOMAINS)
TAPS = tuple(CFG["sources"])


def receipt(split):
    if split not in SPLITS:
        raise ValueError("Unknown speech partition")
    return SPEC.with_name(f"moment_attention_{split}.json")


def require(split, build):
    locked = receipt(split)
    if split != pool.DEV and (
        not FIT.is_file()
        or set(committed(FIT)["models"]) != set(PLAN["training"]["arms"])
    ):
        raise ValueError("Lock every development model first")
    if build and (locked.exists() or (split == pool.DEV and FIT.exists())):
        raise ValueError("Feature partition already frozen")
    pool.require(split, False)


def signature():
    if (
        pool.sha(SPEC)
        != "02cd6d9987191c1c266e0577e701629cdaab636720101b7ee3192e66e3da438d"
        or any(pool.sha(Path(k)) != h for k, h in PLAN["pins"].items())
        or CFG["capacity"] != pool.LIMITS
        or CFG["frozen"] != pool.PLAN["views"]["late"]
    ):
        raise ValueError("Unregistered moment capture")
    pool.protocol()
    return {
        str(p): pool.sha(p)
        for p in (
            SPEC,
            Path("scripts/v6_moment_capture.py"),
            Path("src/adaptive_s2s/moment_ticks.py"),
        )
    }


def projections():
    pins = committed(pool.FIT)["metadata"]["projection"]
    bases = {}
    for k in TAPS:
        key = f"wf{k}"
        path = pool.ROOT / "pca" / (key + ".npz")
        if digest(path) != pins[key]:
            raise ValueError("Changed frozen projection")
        with np.load(path, allow_pickle=False) as z:
            basis = sv.Projection(**dict(z))
        moment_ticks.validate_basis(basis)
        bases[k] = basis
    return bases


def validate(data, ticks):
    counts = pool.audio.valid_ticks(ticks)
    if (
        data.dtype != np.float16
        or data.shape != (int(counts.sum()), 192)
        or not np.isfinite(data).all()
    ):
        raise ValueError("Missing, reordered or nonfinite ticks")


def checked(path, meta, sha):
    if digest(path) != sha:
        raise ValueError("Tick fingerprint changed")
    result = pool.audio.block(path, meta, False)
    if set(result) != {"ticks"}:
        raise ValueError("Unexpected tick data")
    validate(result["ticks"], np.asarray(meta["ticks"]))
    return result["ticks"]


def prefix(root, names):
    if not names or len(names) != len(set(names)):
        raise ValueError("Invalid block list")
    found = {p.name for p in root.iterdir()} if root.exists() else set()
    n = len(found) // 2
    if found != {
        Path(name).with_suffix(ext).name
        for ext in (".npz", ".json")
        for name in names[:n]
    }:
        raise ValueError("Cannot resume noncontiguous or partial capture")
    return n


def streamed(model, x, expected, bases):
    state = None
    blocks = []
    for start in range(0, len(x), 4):
        taps, state = model.step(x[None, start : start + 4], state)
        blocks.append(taps)
    errors = {"hidden": 0.0, "projected": 0.0}
    for k, actual, target in zip(
        CFG["check"], zip(*blocks, strict=True), expected, strict=True
    ):
        stacked = torch.cat(actual, 1)[0]
        hidden = (stacked - target).abs().max().item()
        if not np.isfinite(hidden) or hidden > CFG["tolerance"]["hidden"]:
            raise ValueError("Hidden stream mismatch")
        errors["hidden"] = max(hidden, errors["hidden"])
        if k in bases:
            a = moment_ticks.project(stacked.numpy(), bases[k])
            b = moment_ticks.project(target.numpy(), bases[k])
            difference = float(np.max(np.abs(a - b)))
            if (
                not np.isfinite(difference)
                or difference > CFG["tolerance"]["projected"]
            ):
                raise ValueError("Projected stream mismatch")
            errors["projected"] = max(difference, errors["projected"])
    return errors


@torch.inference_mode()
def block_values(model, frames, ticks, bases, prior, replay):
    if set(bases) != set(TAPS):
        raise ValueError("Missing moment projections")
    pool.validate(prior, "wf", len(ticks))
    counts = pool.audio.valid_ticks(ticks)
    largest = int(counts.argmax())
    groups = iter(pool.batches(counts))
    starts = np.r_[0, counts.cumsum()]
    packed = np.empty((int(starts[-1]), 192), np.float16)
    errors = None

    def observe(x, n):
        nonlocal errors
        group = next(groups)
        if not np.array_equal(n.numpy(), 4 * counts[group]):
            raise ValueError("Changed acoustic length bucketing")
        hidden = model(x, n)
        mask = torch.arange(x.size(1))[None] < n[:, None]
        selected = [
            moment_ticks.project(h[mask].numpy(), bases[k])
            for k, h in zip(CFG["check"], hidden, strict=True)
            if k in bases
        ]
        columns = np.concatenate(selected, axis=1)
        at = 0
        for j, i in enumerate(group):
            end = at + int(counts[i])
            packed[starts[i] : starts[i + 1]] = columns[at:end]
            at = end
            if replay and i == largest:
                length = int(n[j])
                errors = streamed(
                    model, x[j, :length], [h[j, :length] for h in hidden], bases
                )
        return hidden

    pooled = pool.encode(observe, frames, counts, "wf")
    if any(not np.array_equal(prior[k], value) for k, value in pooled.items()):
        raise ValueError("Historical pooled states did not reproduce")
    if next(groups, None) is not None or replay != (errors is not None):
        raise ValueError("Incomplete hidden capture")
    validate(packed, counts)
    return packed, errors


def old_record(split):
    data = (
        committed(pool.INPUTS)
        if split == pool.DEV
        else committed(pool.PRED)["sources"][split]
    )
    record = data["parts"]["wf"]
    if record["inputs"] != pool.stamp(split, "wf") or data["rows"] != record["rows"]:
        raise ValueError("Acoustic source changed")
    return record


def segments(groups):
    offset = 0
    for group, (names, ticks, reader) in enumerate(groups):
        if len(names) != len(ticks) or len(names) != len(set(names)):
            raise ValueError("Duplicate or missing recording")
        for i in range(0, len(names), pool.LIMITS["samples"]):
            j = min(len(names), i + pool.LIMITS["samples"])
            counts = pool.audio.valid_ticks(ticks[i:j])
            yield (
                {
                    "offset": offset,
                    "group": group,
                    "ticks": counts.tolist(),
                    "rows": pool.audio.italy.key(names[i:j]),
                },
                reader,
                i,
                j,
            )
            offset += j - i


def capture(split, seconds=None, verify=False):
    start = perf_counter()
    require(split, not verify)
    pins = signature()
    original = old_record(split)
    files = original["parts"]
    names = sorted(files)
    probes = {names[0], names[len(names) // 2], names[-1]}
    root = ROOT / split
    done = prefix(root, names)
    locked = committed(receipt(split)) if verify else None
    if verify and done != len(names):
        raise ValueError("Missing sealed blocks")
    bases = projections()
    models = None
    blocks, checks = {}, {}
    rows = total = 0
    with pool.recordings(split) as groups:
        for index, (name, (marker, reader, i, j)) in enumerate(
            zip(names, segments(groups), strict=True)
        ):
            path = root / name
            old = pool.ROOT / split / "wf" / name
            if name != f"{rows:05d}.npz" or digest(old) != files[name]:
                raise ValueError("Changed source block or order")
            meta = marker | {"pins": pins, "source": files[name], "split": split}
            fresh = index >= done
            if fresh and seconds is not None and perf_counter() - start >= seconds:
                print("Paused", split, rows, total, flush=True)
                return None
            counts = np.asarray(marker["ticks"])
            if fresh or name in probes:
                if models is None:
                    models = pool.model_for("wf")
                frontend, model = models
                prior = pool.audio.block(old, original["inputs"] | marker, False)
                frames = pool.audio.convolve(
                    reader(i, j), counts, frontend, "cpu", pool.LIMITS["batch"]
                )
                values, errors = block_values(
                    model, frames, counts, bases, prior, name in probes
                )
                if errors is not None:
                    checks[name] = errors
                if fresh:
                    save(path, meta, {"ticks": values})
            expected = locked["blocks"][name] if verify else digest(path)
            actual = checked(path, meta, expected)
            if (fresh or name in probes) and not np.array_equal(actual, values):
                raise ValueError("Tick reconstruction changed")
            blocks[name] = expected
            rows += len(counts)
            total += len(actual)
            if fresh or name in probes:
                print(split, rows, total, round(perf_counter() - start, 2), flush=True)
    if (
        rows != original["rows"]
        or set(checks) != probes
        or pins != signature()
        or prefix(root, names) != len(names)
    ):
        raise ValueError("Incomplete tick replay")
    result = {
        "pins": pins,
        "split": split,
        "rows": rows,
        "ticks": total,
        "blocks": blocks,
        "stream": checks,
    }
    if verify:
        if result != locked:
            raise ValueError("Sealed capture changed")
    else:
        write_once(receipt(split), result)
    print(
        "Verified" if verify else "Sealed", split, rows, total, digest(receipt(split))
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and not 0 < (args.seconds or 0) <= 1800:
        parser.error("Set a positive collection budget of at most 1800 seconds")
    torch.set_num_threads(1)
    capture(args.split, args.seconds, args.verify)
