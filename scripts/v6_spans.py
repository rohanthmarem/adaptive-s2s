import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from v6_conversations import BASE, identities, inventory

OUT = Path("out/encoder_v6/spans")
CORPORA = ("sbc", "ami_scenario")
PAST = 16
MAX_TICKS = 64
HOP = 4


def annotation(source, row):
    if source == "sbc":
        return row["labels"] + [-1] * 3
    labeled = bool(row["ap_types"])
    hesitation = row["dsfl_hesit"]
    if not row["clean"] or not labeled and hesitation is None:
        return None
    return [-1] * 6 + [
        int(row["uncertain"]) if labeled else -1,
        int(row["partial_agree"]) if labeled else -1,
        int(hesitation) if hesitation is not None else -1,
    ]


def bounds(row, available):
    begin, end = [math.floor(float(row[k]) * 12.5 + 1e-8) for k in ("start", "end")]
    end = min(end, available)
    if begin < 0 or not 1 <= end - begin <= MAX_TICKS:
        return None
    return max(0, begin - PAST), begin, end


def checked_entries():
    training, _ = inventory()
    entries = [r for r in training if r["source"] in CORPORA]
    for source in CORPORA:
        folder = BASE / source
        rows = json.loads((folder / "manifest.json").read_text())
        entries.extend(r | {"folder": str(folder), "source": source} for r in rows if r["split"] != "train")
    seen = {}
    for row in entries:
        for key in identities(row) | {("record", row["meeting"]), ("group", row.get("team", row["meeting"]))}:
            if seen.setdefault(key, row["split"]) != row["split"]:
                raise ValueError(f"Non-independent conversation splits: {key}")
    return entries


def examples(rec):
    directory = Path(rec["folder"])
    name = rec["meeting"]
    annotation_dir = directory / "turns" if rec["source"] == "ami_scenario" else directory
    frames = np.load(directory / "causal" / f"{name}.npy", mmap_mode="r")
    with (annotation_dir / f"{name}.jsonl").open() as source:
        for i, line in enumerate(source):
            row = json.loads(line)
            label = annotation(rec["source"], row)
            span = bounds(row, len(frames) // HOP)
            if label is None or span is None:
                continue
            start, begin, end = span
            yield f"{name}/{i}", rec.get("team", name), frames[start * HOP : end * HOP], end - begin, label


def build(folder, split):
    folder.mkdir(exist_ok=True, parents=True)
    entries = [r for r in checked_entries() if r["split"] == split]
    rows = []
    groups = Counter()
    digest = hashlib.sha256()
    temp = folder / f"{split}.part"
    with temp.open("wb") as dest:
        for rec in entries:
            for key, group, frames, length, label in examples(rec):
                data = np.ascontiguousarray(frames, dtype="<f2")
                if data.shape[1] != 42 or not np.all(np.isfinite(data)):
                    raise ValueError(f"Invalid frame inputs in {key}")
                digest.update(data)
                dest.write(data)
                rows.append((key, group, len(data) // HOP, length, label))
                groups[rec["source"]] += 1
    keys, teams, ticks, length, labels = map(np.array, zip(*rows, strict=True))
    if len(set(keys)) != len(keys) or temp.stat().st_size != ticks.sum() * HOP * 42 * 2:
        raise ValueError("Invalid span index")
    temp.replace(folder / f"{split}.f16")
    np.savez(folder / f"{split}.npz", keys=keys, teams=teams, ticks=ticks, length=length,
             labels=labels.astype(np.int8), sha=digest.hexdigest())
    print(split, dict(groups), "positive", (labels == 1).sum(0).tolist(),
          "annotated", (labels >= 0).sum(0).tolist(), flush=True)


class Spans:
    def __init__(self, folder, split):
        self.split = split
        index = folder / f"{split}.npz"
        self.id = hashlib.sha256(index.read_bytes()).hexdigest()
        with np.load(index) as record:
            self.keys = record["keys"]
            self.groups = record["teams"]
            self.ticks = record["ticks"]
            self.length = record["length"]
            self.labels = record["labels"]
            frames = folder / f"{split}.f16"
            with frames.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != str(record["sha"]):
                    raise ValueError("Mismatched frame cache")
        self.offsets = np.cumsum(np.r_[0, self.ticks * HOP])
        self.frames = np.memmap(frames, dtype="<f2", mode="r", shape=(int(self.offsets[-1]), 42))

    def batch(self, rows):
        n = self.ticks[rows].max()
        x = np.zeros((len(rows), n * HOP, 42), dtype=np.float32)
        valid = np.zeros((len(rows), n), dtype=bool)
        for j, i in enumerate(rows):
            end = self.ticks[i]
            x[j, : end * HOP] = self.frames[self.offsets[i] : self.offsets[i + 1]]
            valid[j, end - self.length[i] : end] = True
        return x, valid


def pack(data, destination):
    if data.split != "train":
        raise ValueError("Only the training partition can be packaged")
    temp = destination.with_suffix(".frames")
    compact = np.memmap(temp, mode="w+", dtype=np.int8, shape=data.frames.shape)
    for start in range(0, len(compact), 16384):
        raw = data.frames[start:start + 16384].astype(np.float32)
        compact[start:start + 16384] = np.rint(np.clip(raw, -4, 4) * 31.75)
    archive = destination.with_suffix(".part.npz")
    np.savez(archive, sha=data.id, split=data.split, ticks=data.ticks, length=data.length,
             labels=data.labels, frames=compact)
    del compact
    temp.unlink()
    archive.replace(destination)
    print(destination, len(data.keys), destination.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--pack-train", action="store_true")
    args = parser.parse_args()
    if args.pack_train:
        pack(Spans(args.out, "train"), args.out / "auxiliary.npz")
    else:
        for split in (("test",) if args.test else ("train", "validation")):
            build(args.out, split)
