from __future__ import annotations

import json
import resource
import sys
import zipfile
from time import perf_counter

from scripts.maptask_context import CORPUS, swapped
from scripts.maptask_context import OUTPUT as PREVIOUS
from scripts.maptask_context_cache import INDEX
from scripts.maptask_download import (
    ARCHIVE,
    PLAN,
    ROOT,
    WORK,
    checksum,
    read_checked,
)
from scripts.maptask_eval import match
from scripts.maptask_report import DIR
from scripts.maptask_source import name, xml

PIN = "46339c50921dee8699aef9c4853ccb09e0a1212aa16850a23279340dea34cb3e"
SPEC = json.loads(read_checked(DIR / "mapaction_protocol.json", PIN))
PINS = SPEC["pins"]
HOLDOUTS = {int(k): v for k, v in SPEC["model"]["folds"].items()}
FOLDS = tuple(HOLDOUTS)
ACTS = SPEC["targets"]["act_order"]
OUT = ROOT / SPEC["out"]
CACHE = OUT / "audio"
SOURCE = DIR / "mapaction_inputs.json"
LOCK = DIR / "mapaction_lock.json"
MATRICES = json.loads(read_checked(DIR / "maptask_context_features.json", PINS["sparse"]))["blocks"]
BATCH = 256


def report(start, **facts):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    print(
        json.dumps(
            {**facts, "peak_mib": round(peak, 2), "elapsed": round(perf_counter() - start, 4)},
            allow_nan=False,
            sort_keys=True,
        ),
        flush=True,
    )


def code(names):
    return {k: checksum(ROOT / "scripts" / (k + ".py")) for k in names}


def source(part):
    if part not in SPEC["parts"]:
        raise ValueError("Only training and development are permitted")
    root = WORK / part
    cfg = CORPUS["parts"][part]
    if checksum(root / "integrity.json") != cfg["integrity"]:
        raise ValueError("Changed inventory")
    counts = INDEX["parts"][part]["counts"]
    n = cfg["counts"]["moves"]
    if counts["resolved"] != n or [counts["channels_prefix_checked"], counts["channels_perturbed"]] != [
        2 * n,
        2 * n,
    ]:
        raise ValueError("History audit incomplete")
    return cfg["sha256"]


def rows(part, *, revealed=False):
    cfg = source(part)
    files = ["metadata", "neutral"]
    if part == "train" or revealed:
        files.append("labels")
    buf = [read_checked(WORK / part / (s + ".jsonl"), cfg[s]).splitlines() for s in files]
    items = []
    for lines in zip(*buf, strict=True):
        meta, words, *labels = (json.loads(row) for row in lines)
        item = {k: meta[k] for k in ("id", "role", "speaker", "group", "dialogue", "map", "frames")}
        if item["id"] != words["id"] or not words["text"] or item["role"] not in ("g", "f"):
            raise ValueError("Unaligned lexical input")
        item["text"] = words["text"]
        if labels:
            label = labels[0]
            if label["id"] != item["id"] or label["act"] not in ACTS:
                raise ValueError("Invalid supervision")
            expected = 1 if label["act"] in ACTS[1:3] else 0 if label["act"] == ACTS[0] else None
            if label["target"] != expected or label["next_reply"] not in (None, 0, 1):
                raise ValueError("Unexpected outcome")
            item.update({k: label[k] for k in ("act", "target", "next_reply")})
            if revealed:
                item["overlap_frames"] = meta["overlap_frames"]
        items.append(item)
    if [r["id"] for r in items] != sorted({r["id"] for r in items}):
        raise ValueError("Repeated or disordered move")
    return items


def fold(r):
    return int(r["group"][1])


def separate(train, dev):
    if {fold(r) for r in train} != set(SPEC["model"]["quads"]):
        raise ValueError("Incorrect training groups")
    buckets = [dev, *([r for r in train if fold(r) in quads] for quads in HOLDOUTS.values() if quads)]
    for field in ("id", "speaker", "map", "dialogue", "group"):
        previous = set()
        for bucket in buckets:
            here = {r[field] for r in bucket}
            if not here or previous.intersection(here):
                raise ValueError("Shared " + field)
            previous.update(here)


def identities(items):
    speakers = {r["speaker"] for r in items}
    if checksum(ARCHIVE) != PLAN["annotations"]["sha256"]:
        raise ValueError("Annotation source changed")
    with zipfile.ZipFile(ARCHIVE) as z:
        keys = {
            name(p.get("id")): tuple(p.get(k, "").casefold() for k in ("name", "age", "gender", "birthplace"))
            for p in xml(z, "corpus-resources/maptask-participants.xml")
            if name(p.get("id")) in speakers
        }
    if set(keys) != speakers:
        raise ValueError("Unknown speaker")
    return keys


def divide(train, group, keys):
    quads = HOLDOUTS[group]
    held = [i for i, r in enumerate(train) if fold(r) in quads]
    identities_held = {keys[train[i]["speaker"]] for i in held}
    purge = {r["dialogue"] for r in train if fold(r) not in quads and keys[r["speaker"]] in identities_held}
    fit = [i for i, r in enumerate(train) if fold(r) not in quads and r["dialogue"] not in purge]
    for field in ("speaker", "map", "group", "dialogue"):
        if {train[i][field] for i in fit}.intersection(train[i][field] for i in held):
            raise ValueError("Fold shares " + field)
    if not fit or (group and not held):
        raise ValueError("Empty fold")
    return fit, held


def controls(dev, lengths):
    data = json.loads(read_checked(PREVIOUS / "dev.json", INDEX["parts"]["dev"]["sha256"]))
    if data["ids"] != [r["id"] for r in dev]:
        raise ValueError("History rows changed")
    same_ticks = [{**r, "text": r["text"] + " " + str(int(n))} for r, n in zip(dev, lengths, strict=True)]
    orders = {"ticks": swapped(same_ticks, True), "exact": swapped(dev, True), "broad": swapped(dev, False)}
    for key, order in orders.items():
        if key != "ticks" and data[key] != order:
            raise ValueError("Different context assignment")
        for i, j in enumerate(order):
            if i != j and (dev[i]["dialogue"] == dev[j]["dialogue"] or dev[i]["role"] != dev[j]["role"]):
                raise ValueError("Invalid donor")
            if key != "broad" and dev[i]["text"] != dev[j]["text"]:
                raise ValueError("Donor changed words")
            if key == "ticks" and lengths[i] != lengths[j]:
                raise ValueError("Donor changed tick count")
    changes = {k: [int(i != j) for i, j in enumerate(order)] for k, order in orders.items()}
    for key in ("exact", "broad"):
        h = data["histories"]
        changes["history_" + key] = [int(h[i] != h[j]) for i, j in enumerate(orders[key])]
    return {"orders": orders, "changed": changes}


def summary():
    for file, key in (
        ("corpus", "corpus"),
        ("protocol", "protocol"),
        ("context_inventory", "history"),
        ("context_lock", "previous_lock"),
        ("context_dev", "previous_dev"),
    ):
        if checksum(DIR / ("maptask_" + file + ".json")) != PINS[key]:
            raise ValueError("Changed baseline")
    if checksum(ROOT / "experiments/encoder_v6/map_bridge_dev.json") != PINS["bridge_dev"]:
        raise ValueError("Changed binary reference")
    train = rows("train")
    dev = rows("dev")
    separate(train, dev)
    if set(identities(train).values()).intersection(identities(dev).values()):
        raise ValueError("Shared identity attributes")
    count = match(train)
    if len(count) != SPEC["registration"]["training_pairs"]:
        raise ValueError("Training contrast inventory changed")
    return train, dev


def score_path(arm, quad):
    if arm not in SPEC["arms"] or quad not in FOLDS:
        raise ValueError("Arm or fold unavailable")
    return OUT / "scores" / arm / (str(quad) + ".npz")


def bytes_path(part, kind, quad):
    if part not in SPEC["parts"] or quad not in FOLDS or kind not in ("ticks", "frames", "chunk320"):
        raise ValueError("Unknown audio input")
    stem = kind if kind == "frames" else kind + str(quad)
    return CACHE / part / (stem + ".npy")


def written(path, array):
    import numpy as np

    if path.exists():
        current = np.load(path, mmap_mode="r", allow_pickle=False)
        if current.dtype != array.dtype or not np.array_equal(current, array):
            raise ValueError("Previous audio projection changed")
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(".part")
        with temp.open("wb") as stream:
            np.save(stream, array, allow_pickle=False)
        temp.replace(path)
    return checksum(path)
