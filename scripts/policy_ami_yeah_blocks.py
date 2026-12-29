from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby

import numpy as np

from scripts.policy_ami_yeah import floor, require


ROWS = 128
TICKS = 512
BATCH = 8
WIDTH = 1024
ARMS = ("pair", "acted", "aligned")
LOWER = ("low8", "low16")
HIGH = tuple(f"{arm}{tap}" for arm in ARMS for tap in (20, 24))
VIEWS = (*LOWER, *HIGH)
UNIT_TOLERANCE = 1e-6
RESERVE = 192 * 2**20
PRIVATE_CAP = 3 * 2**30 - RESERVE
OVERHEAD = 128 * 2**10
SIDECARS = 64 * 2**20


@dataclass(frozen=True, slots=True)
class Group:
    key: str
    indices: tuple[int, ...]
    lengths: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Shard:
    number: int
    part: str
    rows: tuple

    @property
    def ticks(self):
        return sum(row.ticks for row in self.rows)

    @property
    def name(self):
        return f"{self.number:04d}"

    def identity(self):
        return floor.sha("".join(floor.line(r.identity()) for r in self.rows))

    def groups(self):
        order = sorted(range(len(self.rows)), key=lambda i: self.rows[i].ticks)
        for start in range(0, len(order), BATCH):
            indices = tuple(order[start:start + BATCH])
            keys = [self.rows[i].item.key for i in indices]
            yield Group(floor.sha(floor.line(keys)), indices, tuple(self.rows[i].ticks for i in indices))


def layout(panels):
    number = 0
    seen = set()
    require(set(panels) == set(floor.PARTS), "unexpected partitions")
    for part in floor.PARTS:
        pending, ticks = [], 0
        for row in panels[part]:
            require(row.part == part and row.item.key not in seen and row.item.role is None, "invalid input order")
            seen.add(row.item.key)
            if row.reason != "eligible":
                continue
            require(row.item.point.issue is None and 1 <= row.ticks <= 16
                    and row.item.point.stop == row.first + 4 * row.ticks,
                    "invalid eligible interval")
            if len(pending) == ROWS or ticks + row.ticks > TICKS:
                yield Shard(number, part, tuple(pending))
                number += 1
                pending, ticks = [], 0
            pending.append(row)
            ticks += row.ticks
        if pending:
            yield Shard(number, part, tuple(pending))
            number += 1


def oracle(shards):
    chosen = set()
    for _, sequence in groupby(shards, key=lambda s: s.part):
        groups = [g for shard in sequence for g in shard.groups()]
        first = min(groups, key=lambda g: (-max(g.lengths), g.key))
        chosen.add(first.key)
        groups.remove(first)
        if groups:
            second = min(groups, key=lambda g: (min(g.lengths) - max(g.lengths), g.key))
            chosen.add(second.key)
    return chosen


def projected(ticks, count, sampled_ticks):
    require(0 < ticks <= 161_248 and 0 < count <= 316 and 0 < sampled_ticks <= min(ticks, 768),
            "outside registered storage envelope")
    size = 16_384 * ticks + 131_072 * sampled_ticks + 2 * count * OVERHEAD + SIDECARS
    require(size <= PRIVATE_CAP, "projected export too large")
    return size


def ensure_space(root, additional):
    require(root.is_dir() and not root.is_symlink(), "invalid private root")
    used = 0
    for entry in root.rglob("*"):
        require(not entry.is_symlink() and (entry.is_dir() or entry.is_file()), "unexpected private file")
        info = entry.stat()
        used += max(info.st_size, info.st_blocks * 512)
    require(0 <= additional <= PRIVATE_CAP - used and shutil.disk_usage(root).free >= additional,
            "insufficient export capacity")
    return used


def schedule(shards):
    chosen = oracle(shards)
    groups = [g for s in shards for g in s.groups()]
    sampled = [g for g in groups if g.key in chosen]
    require(len(chosen) == len(sampled) <= 6 and {s.part for s in shards} == set(floor.PARTS),
            "incomplete replay coverage")
    ticks = sum(s.ticks for s in shards)
    retained = sum(sum(g.lengths) for g in sampled)
    return {"oracle": sorted(chosen), "shards": len(shards), "ticks": ticks, "retained_ticks": retained,
            "groups": len(groups), "projected_bytes": projected(ticks, len(shards), retained),
            "layout_sha256": floor.sha(floor.line([s.identity() for s in shards]))}


def checksum(x):
    require(x.flags.c_contiguous, "expected contiguous array")
    return sha256(memoryview(x)).hexdigest()


def check_array(x, shape, dtype=np.float32):
    require(x.shape == shape and x.dtype == dtype and x.flags.c_contiguous and np.isfinite(x).all(),
            "unexpected array shape, type or value")


def check_units(x):
    norm = np.sqrt(np.einsum("ij,ij->i", x, x, dtype=np.float64))
    require(np.max(np.abs(norm - 1)) <= UNIT_TOLERANCE, "invalid direction norm")


def slices(shard):
    start = 0
    for row in shard.rows:
        yield slice(start, start + row.ticks)
        start += row.ticks


def packed(lengths, views):
    require(set(views) == set(VIEWS), "incomplete acoustic views")
    mask = np.arange(4 * max(lengths))[None, :] < 4 * np.array(lengths)[:, None]
    for tag in VIEWS:
        x = views[tag]
        check_array(x, (*mask.shape, WIDTH))
        require(not np.any(x[~mask]), "nonzero padding")
        valid = x[mask]
        if tag in HIGH:
            check_units(valid)
        yield tag, valid


class Collector:
    def __init__(self, shard, chosen):
        self.shard = shard
        self.expected = {g.key: g for g in shard.groups()}
        self.chosen = chosen
        self.locations = list(slices(shard))
        self.arrays = {arm: np.empty((shard.ticks, WIDTH), np.float32) for arm in ARMS}
        self.hashes = {}

    def add(self, group, views):
        require(self.expected.get(group.key) == group and set(views) == set(VIEWS),
                "missing views or repeated group")
        hashes = {}
        for tag, valid in packed(group.lengths, views):
            hashes[tag] = checksum(valid)
            if group.key in self.chosen:
                self.arrays[f"{group.key}_{tag}"] = valid
            if tag.endswith("24"):
                ticks = valid.reshape(-1, 4, WIDTH).mean(axis=1, dtype=np.float32)
                offset = 0
                for index, n in zip(group.indices, group.lengths, strict=True):
                    self.arrays[tag[:-2]][self.locations[index]] = ticks[offset:offset + n]
                    offset += n
        self.hashes[group.key] = hashes
        del self.expected[group.key]

    def finish(self):
        require(not self.expected, "incomplete context shard")
        return self.arrays, {"frames": self.hashes, "means": {arm: checksum(self.arrays[arm]) for arm in ARMS}}


def validate(stage, shard, chosen, arrays, proof):
    if stage == "stem":
        require(list(arrays) == ["stem"], "unexpected stem fields")
        x = arrays["stem"]
        check_array(x, (shard.ticks * 4, 512), np.float16)
        require(proof == {"stem": checksum(x)}, "changed stem")
        return
    require(stage == "context" and set(proof) == {"frames", "means"} and set(proof["means"]) == set(ARMS),
            "invalid context metadata")
    groups = list(shard.groups())
    require(set(proof["frames"]) == {g.key for g in groups}, "changed batch membership")
    expected = set(ARMS)
    locations = list(slices(shard))
    means = {}
    for arm in ARMS:
        x = means[arm] = arrays[arm]
        check_array(x, (shard.ticks, WIDTH))
        require(checksum(x) == proof["means"][arm] and np.linalg.norm(x, axis=1).max() <= 1 + UNIT_TOLERANCE,
                "changed tick means")
    for group in groups:
        hashes = proof["frames"][group.key]
        require(set(hashes) == set(VIEWS) and all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values()),
                "invalid frame coverage")
        if group.key not in chosen:
            continue
        for tag in VIEWS:
            name = group.key + "_" + tag
            require(name in arrays, "missing replay frames")
            expected.add(name)
            x = arrays[name]
            check_array(x, (4 * sum(group.lengths), WIDTH))
            require(checksum(x) == hashes[tag], "changed sampled frames")
            if tag in HIGH:
                check_units(x)
            if tag.endswith("24"):
                saved = np.vstack([means[tag[:-2]][locations[i]] for i in group.indices])
                require(np.array_equal(x.reshape(-1, 4, WIDTH).mean(axis=1), saved), "invalid sampled tick mean")
    require(len(arrays) == len(expected) and set(arrays) == expected, "unexpected shard tensors")


def receipt(stage, shard, root, parent, proof, file_digest):
    return {"stage": stage, "source_sha256": root, "previous_sha256": parent, "shard": shard.number,
            "part": shard.part, "rows": len(shard.rows), "ticks": shard.ticks, "membership_sha256": shard.identity(),
            "file_sha256": file_digest, "proof": proof}


def synchronize(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish(directory, attempt, stage, shard, root, parent, chosen, arrays, proof):
    pending = attempt / shard.name
    target = directory / shard.name
    require(not os.path.lexists(target), "sealed shard")
    validate(stage, shard, chosen, arrays, proof)
    payload = sum(x.nbytes for x in arrays.values())
    ensure_space(directory.parent, payload + OVERHEAD)
    pending.mkdir(mode=0o700)
    archive = pending / "arrays.npz"
    with archive.open("xb") as fp:
        np.savez(fp, **arrays)
        fp.flush()
        os.fsync(fp.fileno())
    metadata = receipt(stage, shard, root, parent, proof, floor.digest(archive))
    stamp = pending / "receipt.json"
    with stamp.open("x") as fp:
        fp.write(floor.line(metadata))
        fp.flush()
        os.fsync(fp.fileno())
    require(archive.stat().st_size + stamp.stat().st_size <= payload + OVERHEAD, "shard storage bound")
    digest = floor.digest(stamp)
    synchronize(pending)
    require(not os.path.lexists(target), "concurrent shard")
    os.rename(pending, target)
    synchronize(directory)
    return digest


def verify(directory, stage, shard, root, parent, chosen):
    box = directory / shard.name
    require(box.is_dir() and not box.is_symlink() and {p.name for p in box.iterdir()} == {"receipt.json", "arrays.npz"}
            and all(p.is_file() and not p.is_symlink() for p in box.iterdir()), "invalid sealed shard")
    stamp = box / "receipt.json"
    archive = box / "arrays.npz"
    report = json.loads(stamp.read_bytes())
    expected = receipt(stage, shard, root, parent, report["proof"], floor.digest(archive))
    require(floor.line(expected).encode() == stamp.read_bytes(), "changed shard or chain")
    with np.load(archive, allow_pickle=False) as arrays:
        validate(stage, shard, chosen, arrays, report["proof"])
    return floor.digest(stamp)


def prefix(directory, stage, shards, root, chosen, count, head):
    require(0 <= count <= len(shards) and not directory.is_symlink(), "impossible prefix")
    require({p.name for p in directory.iterdir()} == {s.name for s in shards[:count]}, "unexpected shard set")
    parent = root
    for shard in shards[:count]:
        parent = verify(directory, stage, shard, root, parent, chosen)
    require(parent == head, "prefix differs from committed checkpoint")
