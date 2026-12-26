from __future__ import annotations

import json
import math

import numpy as np
from scipy.sparse import csr_matrix, hstack

from scripts.mapaction_data import (
    MATRICES,
    OUT,
    PIN,
    SOURCE,
    SPEC,
    bytes_path,
    code,
)
from scripts.maptask_context_cache import CACHE as LEXICAL
from scripts.maptask_download import checksum, read_checked

INPUTS = "80bccb28300e5f9017d7c2e662ce4577432608f2d2e16bfa83f54b8eb1f5fcfa"
TABLE = json.loads(read_checked(SOURCE, INPUTS))
if TABLE["protocol"] != PIN or TABLE["code"] != code(TABLE["code"]):
    raise ValueError("Changed features")
VARIANTS = ("dev", "reversed", "ticks", "exact", "history_exact", "history_broad")


def branches(arm, group):
    if group:
        return ("held",)
    return VARIANTS if arm == "full" else ("dev",)


def event_matrix(part, block):
    schema = MATRICES[block]
    matrix = schema[part]
    raw = np.frombuffer(read_checked(LEXICAL / block / (part + ".bin"), matrix["sha256"]), np.int32)
    n = matrix["n"]
    ptr = raw[: n + 1]
    col = raw[n + 1 :]
    if (
        ptr[0] != 0
        or ptr[-1] != len(col)
        or len(col) != matrix["nonzero"]
        or np.any(np.diff(ptr) < 0)
        or np.any(col < 0)
        or np.any(col >= schema["width"])
    ):
        raise ValueError("Invalid sparse features")
    return csr_matrix((np.ones(len(col), np.float32), col, ptr), shape=(n, schema["width"]))


def legal_gap(event):
    return all(piece not in event for piece in (" length ", " now ", " last "))


def columns(arm, train_indices):
    words, _, gap, history, *_ = SPEC["arms"][arm]
    active = {}
    for flag, block in zip((words, gap, history), ("current", "gaps", "history"), strict=True):
        if not flag:
            continue
        train = event_matrix("train", block)[train_indices]
        keep = np.bincount(train.indices, minlength=train.shape[1]) >= 8
        if not words and block == "gaps":
            vocabulary = json.loads(
                read_checked(LEXICAL / block / "vocabulary.json", MATRICES[block]["vocab"])
            )
            for name, index in vocabulary.items():
                keep[index] &= legal_gap(name)
        active[block] = np.flatnonzero(keep)
    return active


def sparse(part, indices, active, variant="dev"):
    blocks = []
    for block, which in active.items():
        key = (
            variant.removeprefix("history_")
            if variant.startswith("history_") and block != "current"
            else part
        )
        x = event_matrix(key, block)[indices][:, which]
        lengths = np.diff(x.indptr)
        x.data *= np.repeat(np.sqrt(8 / np.maximum(8, lengths)), lengths)
        blocks.append(x)
    if not blocks:
        return csr_matrix((len(indices), 0), dtype=np.float32)
    return hstack(blocks, format="csr", dtype=np.float32)


def basic(item, words, duration):
    features = [1 if item["role"] == "g" else -1]
    if words:
        count = len(item["text"].split())
        features.extend([math.log(count), int(count == 1)])
    if duration:
        t = math.log(item["frames"] / 20000)
        features.extend([t, t * t])
        if words:
            features.append(t - math.log(count))
    return features


def audio_matrix(part, kind, group):
    path = bytes_path(part, "ticks" if kind == "pool" else kind, group)
    if checksum(path) != TABLE["parts"][part]["files"][path.name]:
        raise ValueError("Stale audio matrix")
    x = np.load(path, allow_pickle=False, mmap_mode="r")
    if x.shape[0] != TABLE["parts"][part]["n"] or x.shape[1] != 5:
        raise ValueError("Audio rows missing")
    return x[:, :2] if kind == "pool" else x


def dense(rows, part, arm, group, indices):
    words, duration, _, _, kind, _ = SPEC["arms"][arm]
    x = np.asarray([basic(rows[i], words, duration) for i in indices], np.float32)
    d = x.shape[1]
    if kind == "none":
        return x, d
    matrix = audio_matrix(part, kind, group)
    data = np.empty((len(indices), d + matrix.shape[1] * matrix.shape[2]), np.float32)
    data[:, :d] = x
    for start in range(0, len(indices), 512):
        selected = indices[start : start + 512]
        data[start : start + len(selected), d:] = matrix[selected].reshape(len(selected), -1)
    return data, d


def normalization(x, metadata):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-5] = 1
    factor = np.reciprocal(scale)
    factor[:metadata] *= 1.35
    if x.shape[1] > metadata:
        factor[metadata:] *= math.sqrt(14 / (x.shape[1] - metadata))
    bounds = 5 * scale
    return mean, factor, bounds


def apply(x, parameters):
    mean, factor, bounds = parameters
    x -= mean
    np.clip(x, -bounds, bounds, out=x)
    x *= factor
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite inputs")
    return x


def change(raw, metadata, variant, orders):
    result = raw.copy()
    if variant == "reversed":
        columns = result[:, metadata:].reshape(len(result), 5, -1)
        columns[:, 2] *= -1
        columns[:, 4] *= -1
    elif variant in ("ticks", "exact"):
        indices = orders[variant]
        for i in range(0, len(result), 512):
            selected = indices[i : i + 512]
            result[i : i + len(selected), metadata:] = raw[selected, metadata:]
    elif variant not in (*VARIANTS, "held"):
        raise ValueError("Unknown control")
    return result


def donors():
    return json.loads(read_checked(OUT / "controls.json", TABLE["controls"]))["orders"]
