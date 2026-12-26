from __future__ import annotations

import json
from array import array
from collections import Counter
from itertools import pairwise
from pathlib import Path

from scripts.maptask_context import OUTPUT, PIN, rows
from scripts.maptask_download import checksum, read_checked, save
from scripts.maptask_report import DIR, encode

HISTORY = "fa6c79fab1ea98aac489ade0f42bc1239a47bda5257bd13b913ec0d871902caa"
INDEX = json.loads(read_checked(DIR / "maptask_context_inventory.json", HISTORY))
BLOCKS = ("current", "gaps", "history")
CACHE = OUTPUT / "sparse"


def lexical(words):
    yield "n" + str(len(words))
    if not words:
        return
    yield "first " + words[0]
    yield "last " + words[-1]
    for word in words:
        yield "word " + word
    for left, right in pairwise(words):
        yield "bigram " + left + " " + right


def events(row, prior, block):
    current = row["text"].split()
    role = row["role"]
    if block == "current":
        yield from lexical(current)
        yield "exact " + row["text"]
        yield "role " + role + " " + row["text"]
        return
    if block == "history":
        for side in ("self", "partner"):
            words = prior[side]["text"].split()
            for event in lexical(words):
                yield side + " " + event
            if words:
                yield side + " join " + words[-1] + " " + current[0]
                yield side + " repeat " + str(words == current)
                yield side + " share " + str(min(3, len(set(words) & set(current))))
                yield side + " role " + role + " " + words[-1]
        return
    if block != "gaps":
        raise ValueError("Unknown feature block")
    for side in ("self", "partner"):
        times = prior[side]
        for field in ("gap", "silence", "span"):
            count = times[field]
            key = side + " " + field
            yield key + " bin " + str(count.bit_length())
            for edge in (1, 2, 4, 8, 16, 32, 64):
                if count < edge:
                    yield key + " below " + str(edge)
        for i, value in enumerate(times["occupancy"]):
            yield side + f" occupancy{i} " + str(value)
    for field in ("gap", "silence"):
        a, b = prior["self"][field], prior["partner"][field]
        floor = field + " " + ("same" if a < b else "other" if a > b else "equal")
        yield floor
        yield floor + " length " + str(len(current))
        yield floor + " role " + role
        yield floor + " now " + row["text"]
        yield floor + " last " + current[-1]


def load(part):
    data = rows(part)
    payload = json.loads(read_checked(OUTPUT / (part + ".json"), INDEX["parts"][part]["sha256"]))
    if payload["ids"] != [r["id"] for r in data] or payload["protocol"] != PIN:
        raise ValueError("Stale histories")
    return data, payload


def vocabulary(data, histories, block):
    frequency = Counter()
    for row, history in zip(data, histories, strict=True):
        frequency.update(set(events(row, history, block)))
    return {k: i for i, k in enumerate(sorted(k for k, v in frequency.items() if v >= 4))}


def materialize(data, histories, permutation, block, vocab, path):
    offsets = array("i", [0])
    indices = array("i")
    for row, j in zip(data, permutation, strict=True):
        keys = set(events(row, histories[j], block))
        indices.extend(sorted(vocab[k] for k in keys if k in vocab))
        offsets.append(len(indices))
    if offsets.itemsize != 4:
        raise RuntimeError("Expected 32-bit indices")
    save(path, offsets.tobytes() + indices.tobytes())
    return {"sha256": checksum(path), "n": len(data), "nonzero": len(indices)}


def prepare():
    train, prior = load("train")
    dev, held = load("dev")
    inventory = {"source": HISTORY, "code": checksum(Path(__file__)), "blocks": {}}
    for block in BLOCKS:
        vocab = vocabulary(train, prior["histories"], block)
        folder = CACHE / block
        path = folder / "vocabulary.json"
        save(path, json.dumps(vocab, sort_keys=True).encode())
        summary = {"vocab": checksum(path), "width": len(vocab)}
        summary["train"] = materialize(
            train, prior["histories"], range(len(train)), block, vocab, folder / "train.bin"
        )
        for name in ("dev",) if block == "current" else ("dev", "exact", "broad"):
            permutation = range(len(dev)) if name == "dev" else held[name]
            summary[name] = materialize(
                dev, held["histories"], permutation, block, vocab, folder / (name + ".bin")
            )
        inventory["blocks"][block] = summary
    path = DIR / "maptask_context_features.json"
    save(path, encode(inventory))
    print(checksum(path))
    print({k: (v["width"], v["train"]["nonzero"]) for k, v in inventory["blocks"].items()})


if __name__ == "__main__":
    prepare()
