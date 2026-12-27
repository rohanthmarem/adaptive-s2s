from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from xml.etree import ElementTree

import numpy as np
from reasoning_floor_data import FEEDBACK, NAME
from reasoning_floor_time.reasoning_floor_time_data import frames

PRE = 4
AFTER = 8
FRAME = 20_000


def channel(archive, meeting, agent):
    name = f"words/{meeting}.{agent}.words.xml"
    result = []
    for node in ElementTree.fromstring(archive.read(name)):
        if node.tag not in ("w", "vocalsound") or node.get("punc") == "true":
            continue
        try:
            a, b = [
                int(Decimal(node.attrib[attr]) * 1_000_000)
                for attr in ("starttime", "endtime")
            ]
        except (KeyError, InvalidOperation, ValueError):
            continue
        if 0 <= a < b:
            result.append((a, b, node.attrib[NAME], node.tag, node.text or ""))
    return sorted(result)


def successor(starts, offset, *, strict=False):
    idx = (bisect_right if strict else bisect_left)(starts, offset)
    return starts[idx] - offset if idx < len(starts) else None


def count_gap(counts, delta):
    counts["n"] += 1
    if delta is None:
        key = "none"
    elif delta == 0:
        key = "at_zero"
    elif delta < 20_000:
        key = "positive_under_20"
    elif delta < 160_000:
        key = "20_to_under_160"
    elif delta < 200_000:
        key = "160_to_under_200"
    elif delta < 500_000:
        key = "200_to_under_500"
    else:
        key = "at_least_500"
    counts[key] += 1


def slices(archive, rows, meta):
    pos = {key: i for i, key in enumerate(meta["id"])}
    if len(pos) != len(meta):
        raise ValueError("Nonunique trigger")
    result = np.empty((len(meta), PRE + AFTER, 42), dtype="<f2")
    masks = np.empty(len(meta), dtype=np.int8)
    profile = {
        k: Counter()
        for k in (
            "all_lexical",
            "anchors",
            "feedback",
            "positive_only",
            "lexical_successor",
            "types",
        )
    }
    checked = Counter()
    for row in rows:
        name = row["meeting"]
        if row["split"] != "train":
            raise ValueError("Unexpected cohort")
        with frames(row).open("rb") as source:
            if np.lib.format.read_magic(source) != (1, 0):
                raise ValueError("Unexpected array")
            shape, order, dtype = np.lib.format.read_array_header_1_0(source)
            if shape != (row["ticks"] * 4, 42) or order or dtype != np.dtype("<f2"):
                raise ValueError("Wrong source layout")
            origin = source.tell()
            for agent, person in row["speakers"].items():
                records = channel(archive, name, agent)
                starts = [r[0] for r in records]
                lexical = [r[0] for r in records if r[3] == "w"]
                for a, b, raw_id, tag, token in records:
                    if tag != "w":
                        continue
                    delta = successor(starts, b)
                    count_gap(profile["all_lexical"], delta)
                    target = (
                        sha256(("floor1/" + raw_id).encode()).hexdigest()[:32].encode()
                    )
                    i = pos.pop(target, None)
                    if i is None:
                        continue
                    r = meta[i]
                    text = "".join(
                        c for c in token.lower() if c.isascii() and c.isalnum()
                    )
                    if (
                        r["speaker"] != person
                        or r["team"] != row["team"]
                        or text != r["word"]
                    ):
                        raise ValueError("Participant or lexical identity changed")
                    idx = bisect_left(starts, b)
                    strict = successor(starts, b, strict=True)
                    count_gap(profile["anchors"], delta)
                    if text in FEEDBACK:
                        count_gap(profile["feedback"], delta)
                        count_gap(profile["positive_only"], strict)
                        count_gap(profile["lexical_successor"], successor(lexical, b))
                        if delta is not None and delta < 160_000:
                            profile["types"][records[idx][3]] += 1
                    bin_index = (
                        min(delta // FRAME, AFTER) if delta is not None else AFTER
                    )
                    if bin_index != r["onset"]:
                        raise ValueError("Original and channel-wise activity differ")
                    masks[i] = (
                        min(strict // FRAME, AFTER) if strict is not None else AFTER
                    )
                    end = b // FRAME
                    first = -(-a // FRAME) + 1
                    if (
                        (end - first) // 4 != r["ticks"]
                        or end - PRE < 0
                        or end + AFTER > shape[0]
                    ):
                        raise ValueError("Original frame coverage differs")
                    source.seek(origin + (end - PRE) * 42 * 2)
                    block = np.fromfile(source, dtype="<f2", count=(PRE + AFTER) * 42)
                    result[i] = block.reshape(PRE + AFTER, 42)
                    checked["exact_offset_on_frame"] += int(b % FRAME == 0)
                    checked["anchored"] += 1
    if (
        pos
        or checked["anchored"] != len(meta)
        or not all(
            np.isfinite(result[i : i + 512]).all() for i in range(0, len(result), 512)
        )
    ):
        raise ValueError("Missing acoustic context")
    details = {key: dict(value) for key, value in profile.items()}
    details["checked"] = dict(checked)
    details["activity_disagreements"] = 0
    details["raw_sha256"] = sha256(memoryview(result)).hexdigest()
    return result, masks, details


def descriptors(raw, horizon, overlap):
    if horizon not in range(1, AFTER + 1):
        raise ValueError("Unsupported deadline")
    if raw.shape != (len(overlap), PRE + AFTER, 42):
        raise ValueError("Wrong acoustic block size")
    output = np.empty((len(raw), 183), np.float32)
    for start in range(0, len(raw), 512):
        stop = start + 512
        output[start:stop] = describe_block(
            raw[start:stop], horizon, overlap[start:stop]
        )
    return output


def describe_block(raw, horizon, overlap):
    before = raw[:, :PRE].astype(np.float32)
    after = raw[:, PRE : PRE + horizon].astype(np.float32)

    def reduce(x):
        bands = x[:, :, :32].reshape(len(x), x.shape[1], 8, 4).mean(3)
        return np.concatenate((bands, x[:, :, 32:]), axis=2)

    past = reduce(before)
    new = reduce(after)
    baseline = past.mean(1)
    observed = new.mean(1)
    changes = observed - baseline
    spectral_jump = np.abs(new[:, 0] - past[:, -1])
    return np.column_stack(
        [
            baseline,
            observed,
            new.std(1),
            new[:, 0],
            new[:, -1],
            np.abs(changes),
            spectral_jump,
            new[:, :, 8:].min(1),
            new[:, :, 8:].max(1),
            overlap,
            observed * overlap[:, None],
            changes * overlap[:, None],
        ]
    ).astype(np.float32)
