from __future__ import annotations

import io
from collections import Counter

import numpy as np

from scripts.reasoning_direct_store import ROOT, parse, require
from scripts.reasoning_first_data import DATA, EVENTS, checked, histories, observations, partition, plan, records
from scripts.reasoning_first_model import (
    WIDTH,
    Head,
    Slots,
    acoustics,
    calibrate,
    lexical,
    loss,
    past,
    solve,
    sparse_base,
)


def split(rows, training, calibration):
    require((tuple(training), tuple(calibration)) in {((2, 6), (8,)), ((4, 8), (6,)), ((2, 4, 6, 8), ())},
            "Unexpected cross-fit")
    fit = [i for i, row in enumerate(rows) if int(row["group"][1]) in training]
    held = [i for i, row in enumerate(rows) if int(row["group"][1]) in calibration]
    require(fit and (not calibration or held), "Empty training fold")
    for key in ("speaker", "map", "group"):
        require(not {rows[i][key] for i in fit}.intersection(rows[j][key] for j in held), "Group leakage")
    return fit, held


def blocks(part, rows, kind):
    spec = plan()["provenance"]
    manifest = partition(part)["sha256"]["manifest"]
    require(kind in ("frames", "alpha157"), "Invalid encoder")
    ledger = parse(checked(ROOT / "out/mapaction/inputs.json", spec["cache_ledger"]))
    stamp = dict(schema=1, manifest=manifest, frontend=spec["frontend"],
                 encoder=spec["frontend" if kind == "frames" else "encoder"])
    total = 0
    for i in range(0, len(rows), 256):
        batch = rows[i:i + 256]
        suffix = f"{part}/{kind}/{i:05d}.npz"
        raw = checked(DATA / "embeddings" / suffix, ledger[suffix])
        with np.load(io.BytesIO(raw), allow_pickle=False) as source:
            require(all(source[k].item() == v for k, v in stamp.items()), "Stale block")
            require(source["ids"].tolist() == [row["id"] for row in batch], "Block order")
            sizes = source["length"]
            require(sizes.dtype == np.int64 and sizes.tolist() == [row["frames"] // 1600 for row in batch],
                    "Incomplete ticks")
            tick_count = int(sizes.sum())
            total += tick_count
            values = source["frames" if kind == "frames" else "hidden"]
            expected = (tick_count * 4, 42) if kind == "frames" else (tick_count, 320)
            require(values.shape == expected and np.isfinite(values).all(), "Invalid sequence")
            yield i, sizes, values
    require(total == spec[part]["ticks"], "Missing complete ticks")


def examples(part, rows):
    cheap = blocks(part, rows, "frames")
    hidden = blocks(part, rows, "alpha157")
    for (i, sizes, x), (j, others, y) in zip(cheap, hidden, strict=True):
        require(i == j and np.array_equal(sizes, others), "Unpaired blocks")
        a = 0
        for k, n in enumerate(sizes):
            b = a + n
            yield rows[i + k]["id"], (x[4 * a:4 * b], y[a:b])
            a = b


def moments(rows, training):
    count = 0
    sums = np.zeros(320)
    gram = np.zeros((320, 320))
    selected = np.zeros(len(rows), bool)
    selected[training] = True
    for i, n, values in blocks("train", rows, "alpha157"):
        mask = np.repeat(selected[i:i + len(n)], n)
        x = values[mask].astype(np.float64)
        count += len(x)
        sums += x.sum(0)
        gram += x.T @ x
    require(count > WIDTH, "Insufficient training ticks")
    center = sums / count
    covariance = gram / count - np.outer(center, center)
    s, axes = np.linalg.eigh(covariance)
    require(np.isfinite(s).all() and s[-WIDTH] > 0, "Singular acoustic projection")
    axes = axes[:, -WIDTH:][:, ::-1].copy()
    sign = np.sign(axes[np.argmax(np.abs(axes), axis=0), np.arange(WIDTH)])
    return center, axes * (sign / np.sqrt(s[-WIDTH:][::-1]))


def projected(rows, training, center, axes):
    n = [rows[i]["frames"] // 1600 for i in training]
    result = np.empty((sum(n), WIDTH))
    selected = np.zeros(len(rows), bool)
    selected[training] = True
    offset = 0
    for i, sizes, values in blocks("train", rows, "alpha157"):
        mask = np.repeat(selected[i:i + len(sizes)], sizes)
        x = values[mask]
        result[offset:offset + len(x)] = (x - center) @ axes
        offset += len(x)
    require(offset == len(result), "Invalid projection length")
    return Slots(result, n)


def fit_head(rows, context, fitting, calibration):
    fit, held = split(rows, fitting, calibration)
    selected = [i for i in fit if rows[i]["event"] is not None]
    valid = [i for i in held if rows[i]["event"] is not None]
    labels = np.array([EVENTS.index(rows[i]["event"]) for i in selected])
    require(set(labels) == {0, 1, 2}, "Missing training class")
    terms = []
    for i in selected:
        row = rows[i]
        terms.append(lexical(row["text"], row["role"], row["frames"]) | past(context[i], row["text"]))
    cheap = np.empty((len(rows), 24))
    for i, sizes, frames in blocks("train", rows, "frames"):
        offset = 0
        for k, n in enumerate(sizes):
            cheap[i + k] = acoustics(frames[offset:offset + 4 * n])
            offset += 4 * n
    cheap = cheap[selected]
    mean = cheap.mean(0)
    scale = cheap.std(0)
    scale[scale < 1e-6] = 1
    vocab, text, linear, base, report = sparse_base(terms, (cheap - mean) / scale, labels)
    del terms, cheap
    center, axes = moments(rows, selected)
    slots = projected(rows, selected, center, axes)
    params, report["slots"] = solve(slots.objective, slots.initial(), base, labels)
    report.update(training=fitting, calibration=calibration, train_n=len(selected), valid_n=len(valid),
                  train_classes=np.bincount(labels).tolist(), vocabulary=len(vocab), slot_parameters=len(params))
    return Head(vocab, text, linear, mean, scale, center, axes, params, np.ones(3)), valid, report


def fit():
    rows = observations("train", records("train"))
    context = histories("train", rows)
    spec = plan()["intervention"]
    calibration = []
    reports = []
    for fold in spec["folds"]:
        head, valid, report = fit_head(rows, context, fold["fit"], fold["calibrate"])
        reports.append(report)
        mask = set(valid)
        for i, (key, (frames, ticks)) in enumerate(examples("train", rows)):
            if i in mask:
                row = rows[i]
                require(row["id"] == key, "Cross-fit identity")
                args = row["text"], row["role"], row["frames"], context[i]
                parts = head.components(*args, frames, ticks)
                calibration.append((head.text_logits(*args), parts.combine("cheap"), parts.residual,
                                    EVENTS.index(row["event"])))
        del head
    text, cheap, residual, y = map(np.array, zip(*calibration, strict=True))
    gt = calibrate(text, y)
    gb = calibrate(cheap, y)
    gr = calibrate(residual, y, gb * cheap)
    scales = np.array([gt, gb, gr])
    require(np.isfinite(scales).all(), "Invalid calibration")
    head, _, final = fit_head(rows, context, spec["refit"], [])
    head.gains[:] = scales
    calibrated = {"text": gt * text, "cheap": gb * cheap, "full": gb * cheap + gr * residual}
    summary = dict(folds=reports, final=final, calibration_n=len(y), scales=scales.tolist(),
                   training_counts=dict(Counter(row["event"] or row["status"] for row in rows)),
                   calibration_nll={k: float(loss(v, y)[0] / len(y)) for k, v in calibrated.items()})
    return head, summary
