from __future__ import annotations

import argparse
import csv
import io
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts import v6_listener_mix_eval as engine
from scripts import v6_listener_mix_subset as held
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

source = held.original
ROOT = "albemo/evaluations/"
HEADER = ["rater", "speaker", "sentence", "true_emotion", "response", "order"]
AFFECTED = frozenset(f"sp{i:02}" for i in range(4, 9))
LABELS = ("zemerim", "neveri", "frike", "gezim", "neutral", "trishtim", "habi")


def table(bank, name):
    with (
        bank.open(ROOT + name) as raw,
        io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream,
    ):
        return list(csv.reader(stream, strict=True))


def published(bank):
    matrix = table(bank, "confusion-counts.csv")
    if (
        len(matrix) != 8
        or any(len(row) != 8 for row in matrix)
        or matrix[0][0] != "intended"
        or set(matrix[0][1:]) != set(LABELS)
        or {row[0] for row in matrix[1:]} != set(LABELS)
    ):
        raise ValueError("Unknown aggregate rating matrix")
    result = np.zeros((7, 7), dtype=np.int64)
    for true, *values in matrix[1:]:
        for label, value in zip(matrix[0][1:], values, strict=True):
            if not re.fullmatch("[0-9]{1,3}", value):
                raise ValueError("Invalid published count")
            result[LABELS.index(true), LABELS.index(label)] = int(value)
    return result


def ballot(bank, name):
    match = re.fullmatch(r"audit_(ev0[1-4])_(sp(?:0[1-9]|10))\.csv", name)
    if not match:
        raise ValueError("Unexpected ballot name")
    filename_id, speaker = match.groups()
    rows = table(bank, name)
    if len(rows) != 43 or rows[0][:6] != HEADER or any(len(row) < 6 for row in rows[1:]):
        raise ValueError("Invalid rating table")
    conflict = filename_id == "ev01" and speaker in AFFECTED
    expected = "ev02" if conflict else filename_id
    if {row[5] for row in rows[1:]} != {str(i) for i in range(1, 43)}:
        raise ValueError("Invalid rating order")
    votes = {}
    for row in rows[1:]:
        who, actor, line, emotion, response = row[:5]
        if actor != speaker or who != expected or not re.fullmatch("[1-6]", line):
            raise ValueError("Unrecognized rating key")
        key = held.Recording(actor, int(line), LABELS.index(emotion))
        if key in votes:
            raise ValueError("Repeated item in one ballot")
        votes[key] = LABELS.index(response)
    return filename_id, expected, speaker, votes


def panel(bank, rows):
    source.check_grid("albemo", rows)
    if [
        source.parse("albemo", f"recordings/sp01/{label}/sentence_1.wav").emotion
        for label in LABELS
    ] != list(range(7)):
        raise ValueError("Label order changed")
    names = [
        name[len(ROOT) :]
        for name in bank.namelist()
        if name.startswith(ROOT + "audit_") and name.endswith(".csv")
    ]
    if (
        len(names) != 30
        or len(set(names)) != 30
        or bank.namelist().count(ROOT + "confusion-counts.csv") != 1
    ):
        raise ValueError("Incorrect Albanian rating inventory")
    index = {k: i for i, k in enumerate(rows)}
    counts = np.zeros((len(rows), 7), dtype=np.int64)
    observed = np.zeros((7, 7), dtype=np.int64)
    raters = [set() for _ in rows]
    discrepancies = set()
    file_counts = Counter()
    for name in sorted(names):
        origin, actual, speaker, items = ballot(bank, name)
        file_counts[origin] += 1
        if origin != actual:
            discrepancies.add(speaker)
        for item, answer in items.items():
            pos = index[item]
            counts[pos, answer] += 1
            observed[item.emotion, answer] += 1
            raters[pos].add(actual)
    if (
        file_counts != {"ev01": 9, "ev02": 9, "ev03": 9, "ev04": 3}
        or discrepancies != AFFECTED
        or not np.all(counts.sum(1) == 3)
        or Counter(map(len, raters)) != {3: 252, 2: 168}
    ):
        raise ValueError("Unexpected coverage or rater pattern")
    if not np.array_equal(observed, published(bank)):
        raise ValueError("Recorded votes differ from the reported matrix")
    return counts / 3, {
        "items": len(rows),
        "files": len(names),
        "responses": int(counts.sum()),
        "votes_per_item": 3,
        "label_order": list(source.ALB["emotion_order"]),
        "strict_majorities": int((counts.max(1) >= 2).sum()),
        "unanimous": int((counts.max(1) == 3).sum()),
        "filename_rater_discrepancies": len(discrepancies),
        "speakers_affected": len(discrepancies),
        "responses_with_conflicting_identity": len(discrepancies) * 42,
        "rows_with_repeated_rater_field": sum(len(r) != 3 for r in raters),
        "distinct_raters_verified": False,
        "policy": "all_recorded_votes_without_reattribution",
        "ignored_extra_columns": True,
        "published_matrix_matches": True,
        "intended_by_response": observed.tolist(),
    }


def read(rows):
    committed(held.PREDICTIONS)
    frozen = held.require_seals()
    path = source.archive_path("albemo")
    sha = source.archive_sha("albemo", path)
    if sha != frozen["archives"]["albemo"] or rows != held.indices("albemo"):
        raise ValueError("Rating source or row order changed")
    with ZipFile(path) as bank:
        p, audit = panel(bank, rows)
    return p, audit | {
        "archive": sha,
        "prediction_hash": digest(held.PREDICTIONS),
        "reader": digest(Path(__file__)),
    }


def save(verify):
    engine.verified()
    _, audit = read(held.indices("albemo"))
    if verify:
        if committed(held.AUDIT) != audit:
            raise ValueError("Rating manifest changed")
    else:
        write_once(held.AUDIT, audit)
    print(audit["responses"], audit["strict_majorities"], audit["unanimous"], digest(held.AUDIT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    save(parser.parse_args().verify)
