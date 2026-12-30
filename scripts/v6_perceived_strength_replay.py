from __future__ import annotations

import csv
import json
import math
import statistics
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import v6_perceived_strength_data as data
from scripts import v6_rav_ratings_data as rav
from scripts.v6_perceived_strength_features import ARMS, CONTROLS, EPS, FITS, LEGACY, extract


def _percentile(ordered, p):
    index = (len(ordered) - 1) * p
    left = math.floor(index)
    right = math.ceil(index)
    return ordered[left] + (index - left) * (ordered[right] - ordered[left])


def _moments(values):
    if not values:
        return 0.0, 0.0
    center = statistics.fmean(values)
    return center, math.sqrt(statistics.fmean((v - center) ** 2 for v in values))


def scalar_features(active, identifier):
    pitch = [float(row[33]) for row in active if row[36] > 0]
    n = len(pitch)
    mean, sd = _moments(pitch)
    sorted_pitch = sorted(pitch)
    base = [len(active) * 0.02, n / len(active), mean, sd]
    base.extend(_percentile(sorted_pitch, p) if n else 0.0 for p in (0.1, 0.9))
    for column in (32, 38, 37):
        base.extend(_moments(active[:, column].tolist()))
    z = [(p - mean) / sd if sd > EPS else 0.0 for p in pitch]
    generator = np.random.Generator(np.random.PCG64(int.from_bytes(identifier[:8], "big")))
    shift = n // 2
    reordered = (z, sorted(z), generator.permutation(z).tolist(), z[n - shift:] + z[:n - shift])
    cosines = [
        [math.cos(math.pi * (i + 0.5) * k / n) for i in range(n)] if k < n else []
        for k in range(1, 9)
    ]
    return np.array([
        base + [
            math.fsum(x * y for x, y in zip(values, kernel, strict=True)) / n if kernel else 0.0
            for kernel in cosines
        ]
        for values in reordered
    ])


def refit(bank, target):
    training = len(target)
    if training % 3 or not training:
        raise ValueError("Replay requires matched level triplets")
    pairs = [(i, j) for i in range(training) for j in range(i - i % 3, i)]
    high, low = np.array(pairs).T
    models = []
    for arm in FITS:
        selected = list(range(20))
        if arm == "energy":
            selected = [0, 6, 7]
        elif arm == "global":
            selected = list(range(12))
        x = bank[arm if arm in ("sorted", "shuffled") else "ordered"][:, selected]
        d = x[high] - x[low]
        y = np.arange(training) % 3 * 30.0 + 20 if arm == "acted" else target
        scale = np.maximum(np.linalg.norm(d, axis=0) / math.sqrt(len(pairs)), 1e-8)
        augmented = np.vstack((d / scale, math.sqrt(10) * np.eye(len(selected))))
        rhs = np.concatenate((y[high] - y[low], np.zeros(len(selected))))
        weights = np.zeros(20, np.float64)
        solved = np.linalg.lstsq(augmented, rhs, rcond=None)[0]
        solved[np.all(d == 0, axis=0)] = 0
        weights[selected] = solved / scale
        models.append(weights)
    return np.stack(models)


def _keys(name):
    modality, channel, emotion, level, line, take, actor = map(int, name[:-4].split("-"))
    if (modality, channel) != (3, 1):
        raise ValueError("Replay requires audio-only speech")
    return actor, line, emotion, level, take


def _predict(bank, weights, names):
    lookup = {_keys(name): i for i, name in enumerate(names)}
    if len(lookup) != 1440:
        raise ValueError("Invalid replay grid")
    rows = []
    for (actor, line, emotion, level, take), i in lookup.items():
        other = lookup[actor % 24 + 1, line, emotion, level, take]
        row = []
        for arm, vector in zip(FITS, weights, strict=True):
            x = bank[arm if arm in ("sorted", "shuffled") else "ordered"][i]
            row.append(math.fsum((x * vector).tolist()))
        shifted = math.fsum((bank["shift"][i] * weights[0]).tolist())
        donor = math.fsum((bank["ordered"][other] * weights[0]).tolist())
        rows.append(row + [shifted, donor, level, 2 - take, take - 1])
    return np.array(rows, dtype=np.float64)


def _cohort(records, source):
    groups = defaultdict(dict)
    for i, row in enumerate(records):
        if row["corpus"] == "cremad" and 0 <= row["fold"] < 4:
            actor, line, emotion, level = Path(row["path"]).stem.split("_")
            if line == "IEO" and emotion != "NEU":
                groups[actor, emotion][level] = i
    indices = [
        group[k] for _, group in sorted(groups.items()) if len(group) == 3
        for k in ("LO", "MD", "HI")
    ]
    names = [Path(records[i]["path"]).stem for i in indices]
    if data.identifiers(names) != source["order"] or len(indices) != source["clips"]:
        raise ValueError("Replay training membership differs")
    chosen = set(names)
    with data.verified(data.CSV).open(newline="") as stream:
        levels = rav.unique(
            (row["fileName"], float(row["meanEmoResp"]))
            for row in csv.DictReader(stream)
            if row["fileName"] in chosen and 100000 <= int(row[""]) < 200000
        )
    return indices, np.array([levels[k] for k in names])


def _transfer(records):
    codes = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgusted", "surprised")
    index = {r["path"]: i for i, r in enumerate(records) if r["corpus"] == "ravdess"}
    rows = {}
    for row in json.loads(data.verified(rav.MANIFEST).read_bytes()):
        parts = (
            3, 1, 1 + codes.index(row["emotion"]), 1 + int(row["intensity"] == "strong"),
            row["sentence"] + 1, int(row["repetition"]), int(row["voice"][1:]),
        )
        name = "-".join(f"{i:02}" for i in parts) + ".wav"
        if name in rows:
            raise ValueError("Duplicate replay stimulus")
        rows[name] = index[row["file"]]
    names = sorted(rows, key=_keys)
    if data.identifiers(names) != data.alignment()["all"]:
        raise ValueError("Replay stimulus order differs")
    return names, [rows[name] for name in names]


def responses(path, sheet, names):
    with zipfile.ZipFile(path) as archive:
        book = ET.fromstring(archive.read("xl/workbook.xml"))
        sheets = [x.attrib["name"] for x in book.findall(".//{*}sheet")]
        if sheet != data.intensity_sheet(sheets):
            raise ValueError("Replay worksheet differs")
    values = rav.unique(rav.speech(path, sheet, set(names)))
    panel = np.array([values[k] for k in names], dtype=np.int64)
    if panel.shape != (len(names), 10) or panel.min() < 1 or panel.max() > 5:
        raise ValueError("Invalid replay intensity response")
    return panel


def _direction(delta):
    return int(delta > EPS) - int(delta < -EPS)


def _bounds(samples):
    ordered = sorted(samples)
    return [_percentile(ordered, p) for p in (0.025, 0.975)]


def _match(a, b):
    if a is None and b is None:
        return
    if a is None or b is None:
        raise ValueError("Independent missing statistic differs")
    if not np.allclose(a, b, rtol=0, atol=1e-10):
        raise ValueError("Independent aggregate differs")


def _ranked(x):
    ranks = {}
    start = 1
    for value, count in sorted(Counter(x).items()):
        ranks[value] = start + (count - 1) / 2
        start += count
    return [ranks[v] for v in x]


def _pearson(x, y):
    if min(x) == max(x) or min(y) == max(y):
        return None
    return statistics.correlation(x, y)


def _centered(x):
    centered = []
    for start in range(0, len(x), 60):
        block = x[start:start + 60]
        mean = statistics.fmean(block)
        centered.extend(v - mean for v in block)
    return centered


def _check_pooled(report, x, y):
    _match(_pearson(x, y), report["pooled_pearson"])
    _match(_pearson(_ranked(x), _ranked(y)), report["pooled_spearman"])
    _match(_pearson(_centered(x), _centered(y)), report["actor_centered_pearson"])
    dx = [a - b for a, b in zip(x[::2], x[1::2], strict=True)]
    dy = [a - b for a, b in zip(y[::2], y[1::2], strict=True)]
    _match(_pearson(dx, dy), report["delta_pearson"])
    tied = [(abs(s) <= EPS, h == 0) for s, h in zip(dx, dy, strict=True)]
    if (
        sum(t for t, _ in tied) != report["model_ties"]
        or sum(t for _, t in tied) != report["human_ties"]
        or tied.count((True, True)) != report["both_tied"]
    ):
        raise ValueError("Independent tie counts differ")


def recount(scores, ratings, names, published):
    grouped = defaultdict(list)
    for i, name in enumerate(names):
        grouped[_keys(name)[:4]].append(i)
    totals = defaultdict(list)
    labels = np.array(ratings, dtype=np.int64).sum(1)
    for key, positions in grouped.items():
        first, second = sorted(positions, key=lambda i: _keys(names[i])[-1])
        sign = _direction(labels[first] - labels[second])
        decisions = [_direction(a - b) for a, b in zip(scores[first], scores[second], strict=True)]
        totals[key[0]].append([(1 + sign * vote) / 2 for vote in decisions])
    for population, actors in (("all", sorted(totals)), ("legacy", list(LEGACY))):
        summary = published[population]
        if any(len(totals[a]) != 30 for a in actors) or summary["support"]["pairs"] != 30 * len(actors):
            raise ValueError("Incomplete speaker contrasts")
        rng = np.random.Generator(np.random.PCG64(510024))
        ids = rng.integers(len(actors), size=(10000, len(actors)))
        weights = np.stack([(ids == i).sum(1) for i in range(len(actors))], axis=1)
        values = np.array([totals[a] for a in actors])
        resampled = weights @ values.sum(axis=1) / (len(actors) * 30)
        selected = [i for i, name in enumerate(names) if _keys(name)[0] in actors]
        means = [int(labels[i]) / 10 for i in selected]
        for j, arm in enumerate(ARMS):
            report = summary["arms"][arm]
            counts = Counter(values[:, :, j].ravel())
            if (counts[1], counts[0]) != (report["wins"], report["losses"]):
                raise ValueError("Independent paired counts differ")
            _match(values[:, :, j].mean(), report["concordance"])
            _match((values[:, :, 0] - values[:, :, j]).mean(), report["ordered_minus_arm"])
            _match(_bounds(resampled[:, j]), report["ci95"])
            _match(_bounds(resampled[:, 0] - resampled[:, j]), report["paired_ci95"])
            _check_pooled(report, scores[selected, j].tolist(), means)
    results = published["all"]["arms"]
    passed = min(results[k]["paired_ci95"][0] for k in CONTROLS) > 0
    if published["decision"] != {
        "ordered_evidence": passed,
        "perceptual_advantage": passed and results["acted"]["paired_ci95"][0] > 0,
    }:
        raise ValueError("Independent decision differs")


def compare(replayed, frozen):
    if (
        replayed.shape != frozen.shape or not np.allclose(replayed, frozen, atol=1e-6, rtol=1e-8)
        or not np.array_equal(
            np.vectorize(_direction)(replayed[::2] - replayed[1::2]),
            np.vectorize(_direction)(frozen[::2] - frozen[1::2]),
        )
    ):
        raise ValueError("Different independent predictions or paired decisions")
    return float(np.abs(replayed - frozen).max())


def reproduce(fit, frozen_weights, fingerprints, frozen_scores):
    records = data.inventory()
    indices, y = _cohort(records, fit["support"])
    train = extract(data.active_rows(records, indices), len(indices), describe=scalar_features)
    coefficients = refit(train, y)
    if not np.array_equal(train.fingerprints, fingerprints) or not np.allclose(
        coefficients, frozen_weights, atol=1e-6, rtol=1e-8
    ):
        raise ValueError("Independent fit differs")
    names, target = _transfer(records)
    held = extract(
        data.active_rows(records, target), len(target), describe=scalar_features,
        exclude=train.fingerprints,
    )
    scores = _predict(held, coefficients, names)
    return {
        "max_weight_error": float(abs(coefficients - frozen_weights).max()),
        "max_score_error": compare(scores, frozen_scores),
        "verified_scores": int(scores.size),
        "verified_pair_directions": int(scores.size // 2),
    }
