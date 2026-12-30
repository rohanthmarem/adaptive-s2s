from __future__ import annotations

import argparse
import json
import math
import time
from bisect import bisect_right
from pathlib import Path

import numpy as np

from scripts import run_v6_crosswave as train
from scripts import v6_crosswave_apple as apple
from scripts import v6_crosswave_features as inputs
from scripts import v6_crosswave_pool as pool
from scripts import v6_polyglot_portable as disk
from scripts import v6_polyglot_portable_source as audio
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as pin
from scripts.v6_rav_ratings_data import committed

ROOT = inputs.ROOT / "portable"
FIT = apple.PLAN.with_name("crosswave_fit.json")
PRED = apple.PLAN.with_name("crosswave_predictions.json")
PROGRAM = Path("scripts/v6_crosswave_portable.py")
CAL = apple.PLAN.with_name("crosswave_export_calibration.json")
BUILT = set()


def receipt(split):
    if split not in disk.SPLITS:
        raise ValueError("Unknown recording panel")
    return apple.PLAN.with_name(f"crosswave_portable_{split}.json")


def folder(split):
    receipt(split)
    path = ROOT / split
    if path.resolve() != path.absolute():
        raise ValueError("Expected local folder")
    return path


def prerequisites():
    from scripts import run_v6_crosswave_export as launcher

    apple.design()
    plan, _ = disk.protocol()
    adapter = train.frozen()
    if train.trained() != adapter:
        raise ValueError("Unverified adapter")
    launcher.verify_calibration()
    if (
        pin(apple.REPORT)
        != "f229439b915cbeecdf734eadd873b2b4be356c44a326f029841798098501115e"
    ):
        raise ValueError("Changed Apple parity")
    return plan, {
        "plan": apple.SHA,
        "worker": pin(PROGRAM),
        "stem": pin(apple.REPORT),
        "adapter": digest(adapter),
        "parity": pin(train.ADAPTED),
        "calibration": pin(CAL),
    }


def design(split, build=False):
    path = receipt(split)
    if build and (
        path.exists() or PRED.exists() or (split == audio.DEV and FIT.exists())
    ):
        raise ValueError("Previously sealed preparation stage")
    if split != audio.DEV and not FIT.is_file():
        raise ValueError("Expected committed reader fit before held recordings")
    plan, stamp = prerequisites()
    if split != audio.DEV:
        from scripts import v6_crosswave_reader as reader

        dev = receipt(audio.DEV)
        validate(committed(dev), stamp | {"split": audio.DEV}, plan)
        reader.verify_fit()
        stamp |= {"development": pin(dev), "fit": pin(FIT)}
    return plan, stamp | {"split": split}


class Reuse:
    def __init__(self, ticks, files):
        self.ticks = ticks
        self.ranges = list(inputs.groups(ticks))
        self.ends = [b for _, b in self.ranges]
        self.files = files
        self.cache = None
        self.index = None

    def __getitem__(self, index):
        if type(index) is not int or not 0 <= index < len(self.ticks):
            raise IndexError(index)
        key = bisect_right(self.ends, index)
        a, b = self.ranges[key]
        if key != self.index:
            name = f"features_{key:03}.npz"
            path = inputs.packet(name)
            audio.require_file(path, self.files[name])
            with np.load(path, allow_pickle=False) as z:
                if set(z.files) != {"frames", "lengths"} or len(z.files) != 2:
                    raise ValueError("Unexpected training arrays")
                frames = z["frames"]
                lengths = z["lengths"]
            if (
                lengths.dtype != np.int64
                or not np.array_equal(lengths, 4 * np.asarray(self.ticks[a:b]))
                or frames.shape != (int(lengths.sum()), 512)
                or frames.dtype != np.float16
                or not np.isfinite(frames).all()
            ):
                raise ValueError("Bad training recording boundary")
            self.cache = np.split(frames, np.cumsum(lengths)[:-1])
            self.index = key
        return self.cache[index - a]


def training(group):
    proof = committed(inputs.INPUTS)
    _, split, rows, ids, ticks = inputs.inventory()
    slots = sorted(group.ranks)
    if (
        split != proof["split"]
        or len(ids) != 5778
        or proof["n"] != len(ids)
        or [group.ranks[i] for i in slots] != list(range(len(ids)))
        or [group.names[i] for i in slots] != [rows[i]["id"] for i in ids]
        or not np.array_equal(group.ticks[slots], ticks)
    ):
        raise ValueError("Training reuse order changed")
    return Reuse(ticks, proof["packs"])


def prepare(rec, start, counts, model, cache):
    if not len(counts) or counts.min() < 1 or counts.max() > pool.MAX_FRAMES // 4:
        raise ValueError("Invalid recording lengths")
    lengths = counts.astype(np.int64) * 4
    frames = np.empty((int(lengths.sum()), 512), np.float16)
    offset = 0
    hashes = []
    for k, n in enumerate(counts):
        i = start + k
        pcm, full = rec.read(i)
        if (
            pcm.dtype != np.float32
            or pcm.shape != (1280 * int(n),)
            or not np.max(np.abs(pcm)) <= 1.1
            or not pool.identifier(full)
        ):
            raise ValueError("Invalid source waveform")
        hashes.append([full, audio.array_hash(pcm)])
        piece = (
            cache[rec.ranks[i]]
            if cache is not None and i in rec.ranks
            else inputs.convolve([pcm], counts[k : k + 1], model)
        )
        if piece.shape != (int(lengths[k]), 512) or piece.dtype != np.float16:
            raise ValueError("Wrong feature extent")
        end = offset + len(piece)
        frames[offset:end] = piece
        offset = end
    result = {"frames": frames, "lengths": lengths}
    pool.check_packet(result)
    return result, hashes


def block(directory, bounds, rec, model, stamp, cache, replay):
    group, start, lo, hi = bounds
    stop = start + hi - lo
    counts = rec.ticks[start:stop]
    path = disk.packet(directory, lo)
    if len(counts) != hi - lo or hi <= lo:
        raise ValueError("Truncated input block")
    meta = {
        "source": stamp,
        "group": group,
        "offset": lo,
        "rows": disk.row_key(rec.names[start:stop]),
        "ticks": counts.tolist(),
        "reuse": sum(i in rec.ranks for i in range(start, stop)),
    }
    proof = None
    if replay or not path.parent.exists():
        data, meta["pcm"] = prepare(
            rec, start, counts, model, None if replay else cache
        )
        if replay:
            proof = disk.packed_sha(data)
        else:
            disk.publish(path, meta, data)
        del data
    sha, local = disk.inspect(path)
    info = json.loads(path.with_suffix(".json").read_bytes())
    if "pcm" not in meta:
        pairs = info["inputs"]["pcm"]
        if len(pairs) != hi - lo or any(
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(map(pool.identifier, pair))
            for pair in pairs
        ):
            raise ValueError("Incomplete clip fingerprints")
        meta["pcm"] = pairs
    if (
        info != {"inputs": meta, "sha": sha}
        or proof is not None
        and proof != sha
        or path.stat().st_size > 44000000
    ):
        raise ValueError("Changed recording, source, order or independent replay")
    with np.load(path, allow_pickle=False) as z:
        if z.files != ["frames", "lengths"] or not np.array_equal(
            pool.check_packet(dict(z)), counts * 4
        ):
            raise ValueError("Mismatched exported lengths")
    return {
        "group": group,
        "lo": lo,
        "hi": hi,
        "ticks": int(counts.sum()),
        "sha": sha,
        "local": local,
    }


def validate(seal, stamp, plan):
    disk.check_seal(seal, stamp, plan)
    if stamp["split"] == audio.DEV and (
        seal["rows"] != 12674
        or seal["ticks"] != 468136
        or seal["reused"] != 5778
        or len(seal["blocks"]) != 199
    ):
        raise ValueError("Changed development recordings or training coverage")


def process(split, seconds, replay):
    started = time.monotonic()
    if seconds is not None and (
        type(seconds) not in (int, float)
        or not math.isfinite(seconds)
        or not 0 < seconds <= 900
    ):
        raise ValueError("Expected a positive time bound up to 900 seconds")
    if replay and split in BUILT:
        raise ValueError("Require fresh process for PCM replay")
    plan, stamp = design(split, build=not replay)
    directory = folder(split)
    blocks = list(disk.layout(plan["ordering"], split))
    ready = disk.prefix(directory, blocks)
    if replay:
        if ready != len(blocks):
            raise ValueError("Complete preparation before replay")
    else:
        BUILT.add(split)
        directory.mkdir(parents=True, exist_ok=True)
    model = apple.load()
    parts = []
    with audio.recordings(split, plan, False) as groups:
        if not np.array_equal(
            [len(x.names) for x in groups], plan["ordering"]["groups"][split]
        ):
            raise ValueError("Changed block geometry")
        cache = training(groups[0]) if split == audio.DEV and not replay else None
        reused = sum(len(g.ranks) for g in groups)
        for i, bounds in enumerate(blocks):
            if seconds is not None and time.monotonic() - started >= seconds:
                print("Paused", split, i, len(blocks), flush=True)
                return False
            result = block(
                directory, bounds, groups[bounds[0]], model, stamp, cache, replay
            )
            parts.append(result)
            if replay or i >= ready:
                print(
                    "Replayed" if replay else "Built", split, result["hi"], flush=True
                )
    seal = {
        "inputs": stamp,
        "rows": parts[-1]["hi"],
        "ticks": sum(b["ticks"] for b in parts),
        "reused": reused,
        "blocks": parts,
    }
    validate(seal, stamp, plan)
    if (
        disk.prefix(directory, blocks) != len(parts)
        or design(split, build=not replay)[1] != stamp
    ):
        raise ValueError("Preparation changed on disk")
    if replay:
        disk.audit(directory, parts)
        disk.lock(receipt(split), seal)
        print(
            "Verified", split, seal["rows"], reused, digest(receipt(split)), flush=True
        )
    else:
        print("Awaiting independent replay", split, seal["rows"], reused, flush=True)
    return True


def frozen(split):
    plan, stamp = design(split)
    seal = committed(receipt(split))
    validate(seal, stamp, plan)
    directory = folder(split)
    bounds = list(disk.layout(plan["ordering"], split))
    if disk.prefix(directory, bounds) != len(bounds):
        raise ValueError("Missing portable blocks")
    disk.audit(directory, seal["blocks"])
    return seal


def segments(split):
    seal = frozen(split)
    directory = folder(split)
    return [(disk.packet(directory, p["lo"]), p) for p in seal["blocks"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=disk.SPLITS)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--seconds", type=float, default=900)
    args = parser.parse_args()
    if not process(args.split, args.seconds, args.verify):
        raise SystemExit(75)


if __name__ == "__main__":
    main()
