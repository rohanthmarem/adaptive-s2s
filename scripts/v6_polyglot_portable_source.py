from __future__ import annotations

import csv
import hashlib
import io
import json
from bisect import bisect_right
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from adaptive_s2s import polyglot_mel as mel
from scripts import v6_italian_data as italy
from scripts import v6_listener_inputs as listener
from scripts import v6_polyglot_inputs as original
from scripts import v6_polyglot_source as source
from scripts.v6_cache import digest

DEV = "development"
DOMAINS = ("cremad", "ravdess", "italian")
REFERENCE = original.ROOT.parent / "listener_reference" / "development.npz"


def manifest(name):
    return json.loads(original.PLAN.with_name(name).read_bytes())


def array_hash(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def require_file(path, expected):
    if path.is_symlink() or not path.is_file() or digest(path) != expected:
        raise ValueError(f"Missing or changed source {path.name}")


def lengths(ticks, rows, frame_limit):
    if (
        ticks.shape != (rows,)
        or ticks.dtype.kind not in "iu"
        or rows < 1
        or ticks.min() < 1
        or ticks.max() > min(mel.MAX_TICKS, 512, frame_limit // 4)
    ):
        raise ValueError("Bad duration or oversized encoder batch")
    return ticks.astype(np.int64)


def reference(split, rows, frame_limit):
    if split == DEV:
        expected = manifest("listener_reference_inputs.json")["inputs"]["arrays"]
        with np.load(REFERENCE, allow_pickle=False) as z:
            ticks, train = z["ticks"], z["train"]
        if (
            train.shape != (rows,)
            or train.dtype != np.bool_
            or array_hash(train) != expected["train"]
            or array_hash(ticks) != expected["ticks"]
        ):
            raise ValueError("Changed development chronology or partition")
        return lengths(ticks, rows, frame_limit), train, None
    record = manifest(listener.LOCK.name)[split]
    info = record["inputs"]
    path = listener.file(split)
    require_file(path, record["sha"])
    with np.load(path, allow_pickle=False) as z:
        ticks = z["ticks"]
    if (
        info["domain"] != split
        or info["n"] != rows
        or ticks.dtype != np.int32
        or int(ticks.sum()) != info["ticks"]
    ):
        raise ValueError("Changed external recording inventory")
    return lengths(ticks, rows, frame_limit), None, info["rows"]


def reuse_available(proof):
    root = original.PACKS
    if root.is_symlink():
        raise ValueError("Expected a local training directory")
    files = {p.name for p in root.iterdir()} if root.exists() else set()
    if files and files != set(proof["files"]) | {Path(k).stem + ".json" for k in proof["files"]}:
        raise ValueError("Partial or foreign training cache")
    return bool(files)


class TrainingMels:
    def __init__(self, ticks, proof, limit):
        self.ticks = ticks
        self.proof = proof
        self.spans = source.spans(ticks, limit)
        self.ends = [end for _, end in self.spans]
        self.shard = None
        self.pieces = []
        if (
            len(ticks) != proof["rows"]
            or int(ticks.sum()) != proof["ticks"]
            or proof["precision"] != "float16"
            or proof["width"] != mel.MELS
            or set(proof["files"]) != {f"mel_{i:03d}.npz" for i in range(len(self.spans))}
        ):
            raise ValueError("Unexpected training shard layout")

    def __getitem__(self, index):
        if not 0 <= index < len(self.ticks):
            raise ValueError("Training rank out of bounds")
        k = bisect_right(self.ends, index)
        start, end = self.spans[k]
        if k != self.shard:
            path = original.PACKS / f"mel_{k:03d}.npz"
            marker = path.with_suffix(".json")
            expected = self.proof["files"][path.name]
            meta = {"pins": self.proof["pins"], "range": [start, end], "split": self.proof["split"]}
            if (
                marker.is_symlink()
                or not marker.is_file()
                or json.loads(marker.read_bytes()) != {"inputs": meta, "sha": expected}
            ):
                raise ValueError("Mismatched training provenance")
            require_file(path, expected)
            self.pieces = []
            self.shard = None
            with np.load(path, allow_pickle=False) as z:
                self.pieces = mel.unpack(z, self.ticks[start:end])
            self.shard = k
        return self.pieces[index - start]


@dataclass
class Recordings:
    names: list[str]
    ticks: np.ndarray
    read: Callable[[int], tuple[np.ndarray, str]]
    ranks: dict[int, int]
    cache: TrainingMels | None = None


def english_order(rows, split, ticks, train):
    if split == DEV:
        ids = [i for i, row in enumerate(rows) if row["fold"] >= 0]
        path = Path(manifest("chunk_teacher_plan.json")["data"]["manifest"])
        require_file(path, manifest("chunk_inputs.json")["manifest"])
        if (
            [rows[i]["id"] for i in ids] != json.loads(path.read_bytes())["ids"]
            or not np.array_equal([rows[i]["fold"] < 4 for i in ids], train)
        ):
            raise ValueError("English development order changed")
    else:
        ids = [
            i for i, row in enumerate(rows) if row["fold"] == -1 and row["corpus"] == split
        ]
    if not np.array_equal([rows[i]["n_ticks"] for i in ids], ticks):
        raise ValueError("English recording durations changed")
    return ids


def english(split, ticks, train, plan, reuse):
    proof = manifest(original.INPUTS.name)
    require_file(source.META, proof["split"])
    require_file(source.INDEX, plan["pcm"]["english_index_sha256"])
    rows, fit, counts = source.selection()
    keys = ("corpus", "id", "path", "fold", "n_ticks", "speaker")
    rows = [{key: row[key] for key in keys} for row in rows]
    original.counts(counts, manifest(original.PLAN.name)["training"])
    ids = english_order(rows, split, ticks, train)
    ranks = {}
    cache = None
    if split == DEV:
        slots = np.flatnonzero(train).tolist()
        if [ids[k] for k in slots] != fit or not np.array_equal(ticks[slots], counts):
            raise ValueError("Training subset does not align with development")
        ranks = {slot: rank for rank, slot in enumerate(slots)}
        if reuse:
            cache = TrainingMels(counts, proof, plan["reuse"]["shard_ticks"])
    load = source.pcm_reader(rows, source.INDEX)
    with np.load(source.INDEX, allow_pickle=False) as z:
        hashes = z["hashes"]

    def read(i):
        row = ids[i]
        return load(row), str(hashes[row])

    return Recordings([rows[i]["id"] for i in ids], ticks, read, ranks, cache)


def publisher(archive, files, train, sizes):
    phases = ("train", "dev") if train is not None else ("train", "dev", "test")
    speakers = {}
    membership = {}
    for part in phases:
        actors = set()
        count = 0
        with archive.open(f"emozionalmente/metadata/split/{part}.csv") as handle:
            for row in csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8-sig")):
                name, actor = row["file_name"], row["actor"]
                if not actor or name in membership or speakers.setdefault(actor, part) != part:
                    raise ValueError("Overlapping Italian speaker or recording")
                membership[name] = part
                actors.add(actor)
                count += 1
        if [count, len(actors)] != sizes[part]:
            raise ValueError("Italian partition changed")
    if train is None:
        selected = listener.italian_files(archive, files)
        if set(files) != set(membership) or selected != [
            f for f in files if membership[f] == "test"
        ]:
            raise ValueError("Italian external assignment changed")
    else:
        selected = [f for f in files if f in membership]
        if len(selected) != len(membership) or not np.array_equal(
            [membership[f] == "train" for f in selected], train
        ):
            raise ValueError("Italian training mask changed")
    return selected


def italian(archive, ticks, train):
    names = publisher(archive, italy.order(archive), train, italy.SPEC["partition"])

    def read(i):
        pcm, size = italy.decode(archive.read(italy.PREFIX + names[i]))
        return pcm, array_hash(pcm[:size])

    return Recordings(names, ticks, read, {})


@contextmanager
def recordings(split, plan, reuse):
    sizes = plan["ordering"]["groups"][split]
    ticks, train, order = reference(split, sum(sizes), plan["feature"]["worker_frame_limit"])
    groups = []
    if split != "italian":
        mask = None if train is None else train[: sizes[0]]
        groups.append(english(split, ticks[: sizes[0]], mask, plan, reuse))

    def validate():
        if (
            len(groups) != len(sizes)
            or any(
                len(g.names) != n or len(set(g.names)) != n or len(g.ticks) != n
                for g, n in zip(groups, sizes, strict=True)
            )
            or order is not None and italy.key(groups[0].names) != order
        ):
            raise ValueError("Mismatched recording group or row order")
        return groups

    if split in (DEV, "italian"):
        with italy.archive() as archive:
            mask = None if train is None else train[-sizes[-1] :]
            groups.append(italian(archive, ticks[-sizes[-1] :], mask))
            yield validate()
    else:
        yield validate()
