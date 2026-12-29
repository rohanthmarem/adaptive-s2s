from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import v6_delivery_features as feats
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

src = feats.src
ps = feats.ps
PLAN = ps.RESULTS / "synthetic_voice_plan.json"
ROOT = src.ROOT / "synthetic_voice"
HERE = Path("scripts/v6_synthetic_voice_data.py")
PARTS = ("train", "validation", "test")
FRAME = 1280


def receipt(key):
    return PLAN.with_name(f"synthetic_voice_{key}.json")


def protocol():
    plan = committed(PLAN)
    if (
        plan["source"] != feats.data.pins(plan["source"])
        or plan["split"] != {"train": 1125, "validation": 230, "test": 220}
        or plan["labels"] != feats.data.TABLE["posterior_order"]
        or plan["families"] != 22
        or plan["sample_rate"] != 16000
        or plan["tick"] != FRAME
        or plan["recordings_per_block"] != 32
    ):
        raise ValueError("Delivery study inputs changed")
    return plan


def index(rows, part, meta, count):
    groups = defaultdict(list)
    seen = set()
    for r in rows:
        if r["split"] != part:
            continue
        key = r["audio_sha256"]
        if (
            not re.fullmatch("[0-9a-f]{64}", key)
            or key in seen
            or not r["utterance_id"]
            or r["sample_rate"] != src.SPEC["audio"]["sr_in"]
            or not 0.08 <= r["duration_seconds"] <= src.SPEC["audio"]["max_seconds"]
        ):
            raise ValueError("Changed audio index")
        seen.add(key)
        groups[r["utterance_id"]].append(
            {k: r[k] for k in ("audio_sha256", "sample_rate", "duration_seconds")}
        )
    if part not in PARTS or len(groups) != count or any(len(pair) != 2 for pair in groups.values()):
        raise ValueError("Missing delivery pair")
    pairs = [sorted(items, key=lambda r: r["audio_sha256"]) for _, items in sorted(groups.items())]
    return {r["audio_sha256"]: r for pair in feats.align(pairs, meta) for r in pair}


def verify(block, ticks, limit):
    if set(block) != {"indices", "ticks", "wave"}:
        raise ValueError("Unexpected delivery packet fields")
    ids, n, wave = (block[k] for k in ("indices", "ticks", "wave"))
    if (
        ids.dtype != np.int32
        or ids.ndim != 1
        or not 0 < len(ids) <= limit
        or len(set(ids)) != len(ids)
        or ids.min() < 0
        or ids.max() >= len(ticks)
        or n.dtype != np.int32
        or not np.array_equal(n, ticks[ids])
        or n.min() < 1
        or wave.dtype != np.float32
        or wave.shape != (FRAME * int(n.sum()),)
        or not np.isfinite(wave).all()
    ):
        raise ValueError("Invalid indexed speech packet")
    return np.split(wave, n.cumsum()[:-1] * FRAME)


def packets(desc, ticks, samples, limit, decode):
    if (
        not desc
        or ticks.shape != (len(desc),)
        or ticks.dtype != np.int32
        or ticks.min() < 1
        or limit <= 0
    ):
        raise ValueError("Expected one duration per recording")
    position = {k: i for i, k in enumerate(desc)}
    seen = set()
    ids = []
    waves = []

    def group():
        selected = np.array(ids, np.int32)
        result = {"indices": selected, "ticks": ticks[selected], "wave": np.concatenate(waves)}
        verify(result, ticks, limit)
        return result

    for sha, blob in samples:
        if sha in seen or not blob:
            raise ValueError("Empty or repeated physical recording")
        seen.add(sha)
        if sha not in position:
            continue
        i = position[sha]
        wave = decode(desc[sha], blob)
        if (
            wave.ndim != 1
            or wave.dtype != np.float32
            or not np.isfinite(wave).all()
            or len(wave) // FRAME != ticks[i]
        ):
            raise ValueError("Waveform duration, values or precision changed")
        ids.append(i)
        waves.append(wave[: int(ticks[i]) * FRAME])
        if len(ids) == limit:
            yield group()
            ids, waves = [], []
    if not set(position).issubset(seen):
        raise ValueError("Missing assigned recordings")
    if ids:
        yield group()


def path_for(part, j):
    return ROOT / "signals" / part / f"{j:04d}.npz"


def fingerprint(part):
    if part not in PARTS:
        raise ValueError("Unknown delivery split")
    if part == "test":
        ps.committed(receipt("fit"))
    return {
        "part": part,
        "code": ps.committed(HERE),
        "design": ps.committed(PLAN),
        "prior": ps.committed(feats.data.receipt("acoustics" if part == "test" else "frames")),
        "grid": ps.committed(feats.data.receipt("pool_grid")),
    }


def check_path(path):
    if path.is_symlink() or path.with_suffix(".json").is_symlink():
        raise ValueError("Unexpected recording link")


def recover(path, meta, ticks, limit, source=None):
    check_path(path)
    if source is not None and not path.exists() and not path.with_suffix(".json").exists():
        verify(source, ticks, limit)
        save(path, meta, source)
    if not cached(path, meta):
        raise ValueError("Mismatched recording block")
    with np.load(path, allow_pickle=False) as raw:
        packet = dict(raw)
    waves = verify(packet, ticks, limit)
    if source is not None and any(not np.array_equal(packet[k], v) for k, v in source.items()):
        raise ValueError("Recording change after reload")
    return packet["indices"], packet["ticks"], waves


def source(part):
    marker = fingerprint(part)
    meta = feats.panel(part)
    ticks = feats.load_raw(feats.part_path(part), meta)["ticks"]
    return marker, meta, ticks


def rows():
    src.verify_file(src.INDEX, src.DATA["examples"])
    with src.INDEX.open("rb") as raw:
        for line in raw:
            item = json.loads(line)
            yield {
                k: item[k]
                for k in (
                    "split",
                    "utterance_id",
                    "audio_sha256",
                    "sample_rate",
                    "duration_seconds",
                )
            }


def packing(part, build, plan):
    marker, meta, ticks = source(part)
    limit = plan["recordings_per_block"]
    n = 2 * plan["split"][part]
    if len(ticks) != n:
        raise ValueError("Recording count mismatch")
    desc = index(rows(), part, meta, src.DATA["totals"][part])
    batches = packets(desc, ticks, feats.shards(part), limit, src.decode) if build else None
    indices = []
    hashes = []
    for j in range(math.ceil(n / limit)):
        path = path_for(part, j)
        value = None
        if batches is not None:
            value = next(batches, None)
            if value is None:
                raise ValueError("Incomplete recording stream")
        ids, _, _ = recover(path, marker | {"block": j}, ticks, limit, value)
        hashes.append(digest(path))
        indices.extend(ids.tolist())
    if batches is not None and next(batches, None) is not None:
        raise ValueError("Extra physical recording")
    if sorted(indices) != list(range(n)) or len(set(hashes)) != len(hashes):
        raise ValueError("Each recording must appear exactly once")
    if marker != fingerprint(part):
        raise ValueError("Recording lineage changed")
    return {
        "stamp": marker,
        "clips": n,
        "ticks": int(ticks.sum()),
        "max_ticks": int(ticks.max()),
        "blocks": hashes,
    }


def signals(part, record, j, ticks, limit):
    path = path_for(part, j)
    check_path(path)
    if record["stamp"]["part"] != part or digest(path) != record["blocks"][j]:
        raise ValueError("Changed signal data")
    return recover(path, record["stamp"] | {"block": j}, ticks, limit)


def prepare(stage, check):
    plan = protocol()
    parts = {"development": PARTS[:2], "test": PARTS[2:]}[stage]
    path = receipt("inputs_" + stage)
    if path.exists() and not check:
        raise ValueError("Waveforms sealed")
    record = {part: packing(part, not check, plan) for part in parts}
    if check:
        if record != committed(path):
            raise ValueError("Recording manifest changed")
    else:
        write_once(path, record)
    for part, v in record.items():
        print(part, v["clips"], v["ticks"], v["max_ticks"], len(v["blocks"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("development", "test"))
    parser.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    prepare(options.stage, options.verify)
