from __future__ import annotations

import math
from collections import Counter
from hashlib import sha256
from zlib import crc32

import numpy as np
from reasoning_floor_context import HASH_WIDTH, NATIVE, POOL, SLICES, coverage
from reasoning_floor_data import FEEDBACK, HISTORY, frame_offset
from reasoning_floor_model import summarize

from .reasoning_floor_time_data import (
    BINS,
    History,
    activity,
    anchors,
    answer,
    frames,
    gold,
    words,
)

DT = np.float32
BASE = SLICES["raw"].start
SPANS = (20_000, 80_000, 160_000, 320_000)
ACTIVE = BASE + 2 * len(SPANS) + 7
TEXT = ACTIVE + 8 + 112
WIDTH = TEXT + POOL
ARMS = {"prior": BASE, "active": ACTIVE, "partner": TEXT, "mixed": WIDTH}
META = np.dtype(
    [
        ("id", "S32"),
        ("team", "U12"),
        ("speaker", "U12"),
        ("word", "U10"),
        ("ticks", "u1"),
        ("overlap", "?"),
        ("shared", "?"),
        ("partner", "?"),
        ("onset", "u1"),
    ]
)
TRUTH = np.dtype([("role", "i1"), ("continuation", "i1"), ("question", "?")])


def recent_actor(word, seen):
    end = word.end - 200_000
    eligible = [
        e
        for e in seen
        if e.speaker != word.speaker and e.text and word.start - HISTORY < e.end <= end
    ]
    if not eligible:
        return []
    last = max(eligible, key=lambda e: e.end)
    if end - last.end > 1_600_000 or any(
        e.speaker != last.speaker and last.end - e.end < 80_000 for e in eligible
    ):
        return []
    selected = sorted(
        (e for e in eligible if e.speaker == last.speaker),
        key=lambda e: (e.end, e.start, e.text),
    )
    return [e.text for e in selected[-8:]]


def lexical(word, tokens, target):
    target[:] = 0
    if not tokens:
        return
    target[:8] = (
        1,
        len(tokens) / 8,
        word.text == tokens[-1],
        word.text in tokens,
        "you" in tokens,
        "we" in tokens,
        tokens[-1] in FEEDBACK,
        bool(set(tokens) & {"what", "which", "who", "where", "why", "when", "how"}),
    )
    buckets = target[8:]

    def add(name, weight):
        value = crc32(name.encode("ascii"))
        buckets[value % len(buckets)] += weight if value & 2**31 else -weight

    for i, token in enumerate(reversed(tokens), 1):
        add("word " + token, 1 / math.sqrt(i))
    add("last " + tokens[-1], 1)
    if len(tokens) > 1:
        add("end " + " ".join(tokens[-2:]), 0.8)


def activity_before(word, seen):
    now = word.end
    selves = [
        e
        for e in seen
        if e.key != word.key
        and e.speaker == word.speaker
        and e.start < now
        and e.end > word.start
    ]
    others = [
        e
        for e in seen
        if e.speaker != word.speaker and e.start < now and e.end > word.start - HISTORY
    ]
    gap = now - max((min(now, e.end) for e in others), default=now - HISTORY)
    return [
        *(
            coverage(events, now - span, now)
            for events in (selves, others)
            for span in SPANS
        ),
        float(bool(selves)),
        math.log1p(gap / 100_000),
        float(gap == 0),
        float(gap < 200_000),
        len({e.speaker for e in others if e.end >= now}),
        len({e.speaker for e in others if e.end > word.start}),
        float(any(e.start >= word.start for e in others)),
    ]


def prefix(history, word, view):
    obs, seen = history.at(word)
    obs.fill(view)
    view[BASE:ACTIVE] = activity_before(word, seen)
    tokens = recent_actor(word, seen)
    lexical(word, tokens, view[ACTIVE:TEXT])
    return obs.overlap, bool(tokens)


def batch(archive, row, stats, inputs):
    part = row["part"]
    key = row["meeting"]
    learning = part in ("fit", "calibrate")
    items = words(archive, row, Counter())
    chosen = list(anchors(items, row, stats))
    size = len(chosen)
    x = np.empty((size, WIDTH), dtype=DT)
    y = np.empty(size, dtype=TRUTH) if learning else None
    meta = np.empty(size, dtype=META)
    history = History(items)
    mapping = gold(archive, row) if learning else None
    with frames(row).open("rb") as source:
        offset = frame_offset(source, row["ticks"])
        for i, (j, w) in enumerate(chosen):
            overlap, has_actor = prefix(history, w, x[i])
            a, b = w.span
            if (a - 1) * 20_000 < w.start or b * 20_000 > w.end:
                raise ValueError("Noncausal frame window")
            source.seek(offset + a * NATIVE * 2)
            raw = source.read((b - a) * NATIVE * 2)
            inputs.update(raw)
            summarize(
                np.frombuffer(raw, dtype="<f2").reshape(b - a, NATIVE).astype(DT),
                x[i, TEXT:],
            )
            meta[i] = (
                w.opaque,
                row["team"],
                w.speaker,
                w.text,
                (b - a) // 4,
                overlap,
                row["shared"],
                has_actor,
                activity(items, j),
            )
            if y is not None:
                y[i] = answer(mapping, items, j)
            if (
                meta["speaker"][i] != w.speaker
                or meta["word"][i] != w.text
                or meta["team"][i] != row["team"]
            ):
                raise ValueError("Truncated metadata")
    if not np.isfinite(x).all() or np.any(meta["onset"] > BINS):
        raise ValueError("Invalid observation for " + key)
    return x, y, meta


def training_set(archive, rows, size=None):
    counts = Counter()
    sources = sha256()
    blocks = []
    storage = np.empty((size, WIDTH + BINS), DT) if size else None
    offset = 0
    for row in rows:
        if row["part"] not in ("fit", "calibrate"):
            raise ValueError("Expected fitting or calibration inputs")
        view, labels, ids = batch(archive, row, counts, sources)
        if storage is not None:
            storage[offset : offset + len(view), :WIDTH] = view
            offset += len(view)
            blocks.append((labels, ids))
        else:
            blocks.append((view, labels, ids))
    if storage is not None:
        if offset != size:
            raise ValueError("Unregistered training size")
        x = storage
        y, meta = (np.concatenate(parts) for parts in zip(*blocks, strict=True))
    else:
        x, y, meta = (np.concatenate(parts) for parts in zip(*blocks, strict=True))
    return (
        x,
        y,
        meta,
        {
            "counts": dict(counts),
            "raw_frames_sha256": sources.hexdigest(),
            "anchor_sha256": sha256(meta["id"].tobytes()).hexdigest(),
            "outcomes_sha256": sha256(y.tobytes()).hexdigest(),
        },
    )


def scales(x):
    center = x.mean(axis=0, dtype=np.float64)
    var = np.einsum("ij,ij->j", x, x, dtype=np.float64) / len(x) - center**2
    multiplier = np.minimum(1 / np.sqrt(np.maximum(var, 1e-12)), 6)
    multiplier[0] = 1
    center[0] = 0
    multiplier[SLICES["duration"]] *= 0.6
    multiplier[SLICES["context"]] *= 0.65
    multiplier[BASE - HASH_WIDTH : BASE] *= 0.45
    multiplier[BASE:ACTIVE] *= 0.65
    multiplier[ACTIVE : ACTIVE + 8] *= 0.55
    multiplier[ACTIVE + 8 : TEXT] *= 0.3
    multiplier[TEXT:] = (
        np.minimum(1 / np.sqrt(np.maximum(var[TEXT:], 1e-12)), 50) * 0.32
    )
    return center.astype(DT), multiplier.astype(DT)


def standard(x, mu, scale):
    data = np.empty_like(x)
    np.subtract(x, mu, out=data)
    data *= scale
    return np.clip(data, -5, 5, out=data)
