from __future__ import annotations

import csv
import io
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import v6_listener_mix_ratings as reader
from scripts import v6_listener_mix_subset as held

NAMES = ("zemerim", "neveri", "frike", "gezim", "neutral", "trishtim", "habi")
FOLDER = "albemo/evaluations/"


def reference(offset):
    return [
        ["intended", *NAMES],
        *[
            [n, *[str(120 * int(i == j) + 60 * int((i + offset) % 7 == j)) for j in range(7)]]
            for i, n in enumerate(NAMES)
        ],
    ]


def grid():
    return [
        held.Recording(f"sp{who:02}", line, tag)
        for who in range(1, 11)
        for line in range(1, 7)
        for tag in range(7)
    ]


def material():
    output = {FOLDER + "confusion-counts.csv": reference(1)}
    for i in range(1, 11):
        for pos, writer in enumerate(
            [j for j in (1, 2, 3, 4) if j != {2: 1, 4: 2, 3: 3}.get(i, 4)]
        ):
            speaker = f"sp{i:02}"
            file = f"{FOLDER}audit_ev{writer:02}_{speaker}.csv"
            apparent = 2 if writer == 1 and 4 <= i <= 8 else writer
            output[file] = [
                ["rater", "speaker", "sentence", "true_emotion", "response", "order", ""],
                *[
                    [
                        f"ev{apparent:02}",
                        speaker,
                        str(line),
                        name,
                        NAMES[(tag + int(pos == 2)) % 7],
                        str((line - 1) * 7 + tag + 1),
                        "extra",
                    ]
                    for line in range(1, 7)
                    for tag, name in enumerate(NAMES)
                ],
            ]
    return output


def opened(entries):
    target = io.BytesIO()
    with ZipFile(target, "w") as z:
        for name, body in entries.items():
            buf = io.StringIO()
            csv.writer(buf).writerows(body)
            z.writestr(name, buf.getvalue().encode("utf-8-sig"))
    target.seek(0)
    return ZipFile(target)


def test_recover_votes_by_full_key_and_validate_external_matrix():
    inputs = material()
    for name, body in inputs.items():
        if name.endswith("sp02.csv"):
            body[1:] = body[1:][::-1]
    rows = grid()[::-1]
    with opened(inputs) as z:
        p, audit = reader.panel(z, rows)
    assert p.shape == (420, 7)
    for row, distribution in zip(rows, p, strict=True):
        expected = np.zeros(7)
        expected[row.emotion] = 2 / 3
        expected[(row.emotion + 1) % 7] = 1 / 3
        np.testing.assert_allclose(distribution, expected)
    assert audit["responses"] == 1260
    assert audit["filename_rater_discrepancies"] == 5
    assert audit["rows_with_repeated_rater_field"] == 168
    assert audit["distinct_raters_verified"] is False
    assert audit["published_matrix_matches"] is True
    assert audit["strict_majorities"] == 420
    assert "ev01" not in str(audit)
    assert "sp04" not in str(audit)


@pytest.mark.parametrize(
    "column,bad",
    [
        (0, "ev09"),
        (1, "sp06"),
        (2, "0"),
        (2, "1.0"),
        (3, "happy"),
        (3, "habi"),
        (4, ""),
        (4, "fear"),
        (5, "2"),
        (5, "-5"),
        (5, "1.0"),
    ],
)
def test_reject_changed_ballot(column, bad):
    data = material()
    data[FOLDER + "audit_ev01_sp01.csv"][1][column] = bad
    with opened(data) as z, pytest.raises(ValueError):
        reader.panel(z, grid())


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "missing",
        "added",
        "keys",
        "order",
        "header",
        "matrix",
        "transpose",
        "mismatch",
        "wrong_actor",
        "short",
        "manifest",
    ],
)
def test_refuse_nonconforming_release(fault):
    entries = material()
    path = FOLDER + "audit_ev01_sp01.csv"
    body = entries[path]
    rows = grid()
    matrix = entries[FOLDER + "confusion-counts.csv"]
    match fault:
        case "duplicate":
            body[2][2:4] = body[1][2:4]
        case "missing":
            del entries[path]
        case "added":
            entries[FOLDER + "audit_ev04_sp01.csv"] = body
        case "keys":
            rows[0] = rows[1]
        case "order":
            body[18][5] = "0"
        case "header":
            body[0][0] = "other"
        case "matrix":
            matrix[3][2] = "120"
        case "transpose":
            matrix[1:] = reference(-1)[1:]
        case "mismatch":
            for row in body[1:]:
                row[0] = "ev02"
        case "wrong_actor":
            for row in body[1:]:
                row[1] = "sp04"
        case "short":
            body[3] = body[3][:5]
        case "manifest":
            entries[FOLDER + "audit_foo.csv"] = entries.pop(path)
    with opened(entries) as z, pytest.raises(ValueError):
        reader.panel(z, rows)


def test_no_labels_without_prediction_lock(monkeypatch):
    def refuse(_):
        raise ValueError("Not committed")

    def unexpected(*args, **kwargs):
        raise AssertionError("Attempt to open the archive before commit")

    monkeypatch.setattr(reader, "committed", refuse)
    monkeypatch.setattr(reader, "ZipFile", unexpected)
    with pytest.raises(ValueError, match="Not committed"):
        reader.read(grid())


def test_exclude_whole_speakers_even_when_just_one_file_is_inconsistent():
    from scripts import v6_listener_mix_score as score

    actors = np.repeat(["A", "B", "C"], 2)
    arms = {
        score.PRIMARY: {
            "listener_ce": np.array([100.0, 100.0, 1.0, 1.0, 2.0, 2.0]),
            "majority_accuracy": np.array([1.0, 1.0, 0.0, 1.0, np.nan, 1.0]),
        },
        "other": {
            "listener_ce": np.full(6, 2.0),
            "majority_accuracy": np.array([0.0, 0.0, 0.0, 0.0, np.nan, 1.0]),
        },
    }
    results = score.sensitivity(arms, actors, {"A"})
    assert (results["rows"], results["strict"], results["actors"]) == (4, 3, 2)
    assert results["means"][score.PRIMARY]["listener_ce"] == 1.5
    assert results["effects"]["other"]["listener_ce"]["delta"] == pytest.approx(-0.5)
    assert results["effects"]["other"]["majority_accuracy"]["delta"] == pytest.approx(1 / 3)
    for bad in ({"X"}, {"A", "B", "C"}):
        with pytest.raises(ValueError):
            score.sensitivity(arms, actors, bad)
