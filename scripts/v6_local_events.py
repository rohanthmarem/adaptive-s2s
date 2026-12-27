import json
import math
import re
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import torch
from prepare_conversation import ANNOTATIONS, BASE, DIGEST
from torch.nn import functional as F
from v6_boundaries import fingerprint
from v6_spans import checked_entries

PROTOCOL = Path("experiments/encoder_v6/local_events_protocol.json")
CONFIG = json.loads(PROTOCOL.read_text())
TICKS = CONFIG["window_ticks"]
EVENTS = CONFIG["events"]
STEP = CONFIG["tick_ms"] / 1000
LAGS = CONFIG["lags"]
WORK = Path("out/encoder_v6/local_events")


def reparans(root, names):
    mapping = {name: i for i, name in enumerate(names)}
    if len(mapping) != len(names):
        raise ValueError("Duplicate word IDs")
    ids = set()
    for tag in root.iter("dsfl"):
        if not any(x.get("role") == "dsfl-type" and x.get("href", "").endswith("#id(ami_dsfl_18)") for x in tag):
            continue
        for child in tag.iter():
            if child.tag.split("}")[-1] != "child":
                continue
            keys = re.findall(r"id\(([^)]+)\)", child.get("href", ""))
            if len(keys) not in (1, 2) or not all(k in mapping for k in keys) or mapping[keys[0]] > mapping[keys[-1]]:
                raise ValueError("Invalid word range in AMI disfluency annotation")
            ids.update(names[mapping[keys[0]]:mapping[keys[-1]] + 1])
    return ids


def annotations(archive, row):
    for channel in row["speakers"]:
        name = f"{row['meeting']}.{channel}"
        words = ElementTree.fromstring(archive.read(f"words/{name}.words.xml"))
        names = [item.get("{http://nite.sourceforge.net/}id") for item in words]
        edited = set()
        if row["has_disfluency"]:
            dsfl = ElementTree.fromstring(archive.read(f"disfluency/{name}.disfluency.xml"))
            edited = reparans(dsfl, names)
        for item, wid in zip(words, names, strict=True):
            if item.tag != "w" or item.get("punc") == "true":
                continue
            start, end = (float(item.get(key, "nan")) for key in ("starttime", "endtime"))
            if 0 <= start < end < math.inf:
                yield start, end, wid in edited


def labels(events, overlap, words, annotated):
    n = len(events)
    if events.shape != (n, 2) or overlap.shape != (n,):
        raise ValueError("Unaligned AMI annotations")
    target = np.zeros((n, len(EVENTS)), np.int8)
    target[:, :2] = events
    target[:, 2] = overlap.astype(np.int8) - 1
    if not annotated:
        target[:, 3] = -1
    for start, end, edit in words:
        stop = math.ceil(end / STEP - 1e-8)
        if 0 < stop <= n:
            target[stop - 1, 4] = 1
            if annotated and edit:
                target[math.floor(start / STEP + 1e-8):stop, 3] = 1
    if not np.isin(target, [-1, 0, 1]).all():
        raise ValueError("Invalid frame labels")
    return target


def aligned(block, lag):
    if lag not in LAGS or block.size(1) != TICKS:
        raise ValueError("Invalid time alignment")
    return block[:, CONFIG["burn_in"] + lag:TICKS - max(LAGS) + lag]


def window_starts(ticks, split):
    count = min(CONFIG["windows_per_meeting"][split], ticks // TICKS)
    return np.linspace(0, ticks // TICKS - 1, count, dtype=int) * TICKS


def examples(row, archive):
    root, name = Path(row["folder"]), row["meeting"]
    frames = np.load(root / "causal" / f"{name}.npy", mmap_mode="r")
    events = np.load(root / "events" / f"{name}.npy")
    overlap = np.load(root / "overlap" / f"{name}.npy")
    target = labels(events, overlap, annotations(archive, row), row["has_disfluency"])
    if not 0 <= len(frames) - 4 * len(target) < 4:
        raise ValueError(f"Misaligned features for {name}")
    starts = window_starts(len(target), row["split"])
    count = len(starts)
    x = frames[:len(target) * 4].reshape(-1, 4, 42)
    windows = starts[:, None] + np.arange(TICKS)
    return x[windows].reshape(count, TICKS * 4, 42), target[windows], np.repeat(row["team"], count)


def prepare(split):
    archive_path = BASE / ANNOTATIONS
    if fingerprint(archive_path) != DIGEST:
        raise ValueError("Unexpected manual annotation archive")
    rows = [r for r in checked_entries() if r["source"] == "ami_scenario" and r["split"] == split]
    with ZipFile(archive_path) as archive:
        panels = [examples(r, archive) for r in rows]
    x, y, teams = (np.concatenate(v) for v in zip(*panels, strict=True))
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite inputs")
    return x, y, teams


def logits(fitted, x):
    return F.linear(x.float(), fitted["weight"], fitted["bias"])


def event_batches(features, keep):
    width = features.size(-1)
    rows = keep.nonzero().flatten()
    centers, scales = [], []
    for block in features.split(16, dim=-1):
        columns = block.reshape(-1, block.size(-1))[rows].float()
        centers.append(columns.mean(0))
        scales.append(columns.std(0, unbiased=False))
    center, scale = torch.cat(centers), torch.cat(scales).clamp_min(.05)

    def select(indices):
        offsets = rows[indices]
        return features[offsets // features.size(1), offsets % features.size(1)].reshape(-1, width).float()

    return center, scale, select


def categorical_batches(features, keep, size):
    if features.ndim != 3 or features.dtype != torch.uint8 or not 1 <= size <= 256:
        raise ValueError("Expected byte tokens with known codebook size")
    ids = features.flatten(0, 1)[keep].long()
    if ids.max() >= size:
        raise ValueError("Unknown token")
    columns = ids + size * torch.arange(ids.size(1))
    width = size * ids.size(1)
    counts = torch.bincount(columns.flatten(), minlength=width)
    frequency = counts.double() / len(ids)
    scale = (frequency * (1 - frequency)).sqrt().float().clamp_min(.05)

    def select(indices):
        chosen = columns[indices]
        return torch.zeros(len(chosen), width).scatter_(1, chosen, 1.)

    return frequency.float(), scale, select


def fit(features, labels, epochs=12, *, bounded=False, categories=None):
    if features.shape[:2] != labels.shape[:2] or labels.size(-1) != len(EVENTS):
        raise ValueError("Unaligned event data")
    y = labels.flatten(0, 1).float()
    keep = (y >= 0).any(1)
    y = y[keep]
    positive, negative = (y == 1).sum(0), (y == 0).sum(0)
    if not ((positive > 0) & (negative > 0)).all():
        raise ValueError("Both positive and negative training examples required")
    if bounded or categories is not None:
        if categories is None:
            mean, scale, select = event_batches(features, keep)
        else:
            mean, scale, select = categorical_batches(features, keep, categories)

        def normalized(indices):
            return (select(indices) - mean) / scale
    else:
        x = features.flatten(0, 1).float()
        if not keep.all():
            x = x[keep]
        mean = x.mean(0)
        scale = x.std(0, unbiased=False).clamp_min(0.05)
        scaled = (x - mean) / scale
        select, normalized = x.__getitem__, scaled.__getitem__
    rng = torch.Generator().manual_seed(CONFIG["seed"])
    weight = torch.zeros(len(EVENTS), len(mean), requires_grad=True)
    bias = (positive / negative).log().requires_grad_()
    opt = torch.optim.AdamW([weight, bias], lr=0.02, weight_decay=0.03)
    batch_size = max(32, min(4096, len(y) // 16))
    for epoch in range(epochs):
        opt.param_groups[0]["lr"] = 0.02 * (1 - 0.95 * epoch / epochs)
        for idx in torch.randperm(len(y), generator=rng).split(batch_size):
            output = F.linear(normalized(idx), weight, bias)
            valid = (y[idx] >= 0).float()
            loss = F.binary_cross_entropy_with_logits(output, y[idx].clamp_min(0), reduction="none")
            objective = ((loss * valid).sum(0) / valid.sum(0).clamp_min(1)).sum()
            opt.zero_grad(set_to_none=True)
            objective.backward()
            opt.step()
    projection = weight.detach() / scale
    result = {"weight": projection, "bias": bias.detach() - projection @ mean}
    sample = slice(64)
    torch.testing.assert_close(logits(result, select(sample)), F.linear(normalized(sample), weight, bias),
                               atol=2e-5, rtol=2e-5)
    return result
