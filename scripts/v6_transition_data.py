import argparse
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts import v6_zed as zed
from scripts.v6_cache import digest
from scripts.v6_context import META, waveform

SEQUENCES = ("ne", "en", "nen", "e")
RECIPE = zed.DESIGN.with_name("transition_design.json")
SAMPLES = 1280
RATE = 16000


def plan(rows, split, repeats, seed):
    if split not in {"train", "validation"} or repeats < 1:
        raise ValueError("Expected train or validation actors")
    spec = zed.SPEC["training"]
    folds = spec["folds"] if split == "train" else [spec["selection_fold"]]
    grouped = defaultdict(lambda: defaultdict(list))
    actors = {}
    files = set()
    for row in rows:
        speaker = row["speaker"]
        key = row["corpus"], row["fold"]
        if actors.setdefault(speaker, key) != key or row["path"] in files:
            raise ValueError("Actor or clip crosses the split")
        files.add(row["path"])
        if row["fold"] in folds and row["label"] in zed.LABELS:
            grouped[speaker][row["label"]].append(row["path"])
    recipes = []
    rng = np.random.default_rng(seed)
    for speaker, clips in sorted(grouped.items()):
        if set(clips) != set(zed.LABELS) or len(clips["neutral"]) < 2:
            raise ValueError("Incomplete transition inventory")
        corpus, fold = actors[speaker]
        for _ in range(repeats):
            for target in zed.LABELS[1:]:
                for slots in SEQUENCES:
                    event = str(rng.choice(sorted(clips[target])))
                    neutral = iter(
                        rng.choice(
                            sorted(clips["neutral"]),
                            size=slots.count("n"),
                            replace=False,
                        )
                    )
                    paths = [
                        event if slot == "e" else str(next(neutral)) for slot in slots
                    ]
                    recipes.append(
                        {
                            "corpus": corpus,
                            "speaker": speaker,
                            "fold": fold,
                            "target": target,
                            "files": paths,
                            "slots": slots,
                        }
                    )
    if not recipes:
        raise ValueError("Empty panel")
    return recipes


def fingerprint(rows):
    paths = {p for example in rows for p in example["files"]}
    h = hashlib.sha256(json.dumps(rows, sort_keys=True).encode())
    for p in sorted(paths):
        h.update(bytes.fromhex(digest(Path(p))))
    return h.hexdigest()


@lru_cache(maxsize=36)
def trim(filename):
    pcm = waveform(Path(filename))
    if pcm.ndim != 1 or not np.isfinite(pcm).all() or len(pcm) < 320:
        raise ValueError("Expected mono input")
    frames = np.pad(pcm, (0, -len(pcm) % 320)).reshape(-1, 320)
    energy = (frames**2).mean(axis=1)
    if energy.max() <= 0:
        raise ValueError("Silent clip")
    active = np.flatnonzero(energy >= energy.max() * 1.0e-4)
    start = max(0, int(active[0]) - 3) * 320
    stop = (int(active[-1]) + 4) * 320
    return pcm[start:stop]


def assemble(item, read=trim):
    parts = [read(p) for p in item["files"]]
    k = item["slots"].index("e")
    start = sum(map(len, parts[:k]))
    end = start + len(parts[k])
    pcm = np.concatenate(parts)
    labels = zed.reference(len(pcm) / RATE, item["target"], start / RATE, end / RATE)
    return np.pad(pcm, (0, -len(pcm) % SAMPLES)), labels


def recipe():
    params = json.loads(RECIPE.read_bytes())
    for path, sha in params["sources"].items():
        if digest(Path(path)) != sha:
            raise ValueError(f"Altered transition input {path}")
    return params


def panel(split):
    spec = recipe()
    items = plan(json.loads(META.read_bytes()), split, spec["repeats"], spec["seed"])
    if fingerprint(items) != spec["panels"][split]:
        raise ValueError("Unverified transition assemblies")
    return items


def prepare(split):
    import torch

    from adaptive_s2s.causal_prosody import extract_causal_frames

    torch.set_num_threads(1)
    items = panel(split)
    dest = zed.WORK / "development" / split
    dest.mkdir(parents=True, exist_ok=True)
    tag = digest(RECIPE)
    total = 0
    for offset in range(0, len(items), 24):
        path = dest / f"{offset:05}.npz"
        if not path.exists():
            x, y = [], []
            for item in items[offset : offset + 24]:
                pcm, ref = assemble(item)
                frames = extract_causal_frames(pcm)[0]
                if frames.shape != (len(ref) * 4, 42) or not np.isfinite(frames).all():
                    raise ValueError("Wrong causal feature alignment")
                x.append(frames)
                y.append(ref)
            temp = path.with_suffix(".partial.npz")
            np.savez(
                temp,
                x=np.concatenate(x),
                y=np.concatenate(y),
                n=list(map(len, y)),
                tag=tag,
                offset=offset,
                split=split,
            )
            temp.replace(path)
        with np.load(path, allow_pickle=False) as record:
            if (
                str(record["tag"]) != tag
                or str(record["split"]) != split
                or int(record["offset"]) != offset
            ):
                raise ValueError("Stale transition cache")
            total += int(record["n"].sum())
        if offset % 240 == 0:
            print(split, offset, len(items), total, flush=True)
    print(split, len(items), total, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["train", "validation"])
    prepare(parser.parse_args().split)
