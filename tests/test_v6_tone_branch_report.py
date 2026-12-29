import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scripts import v6_tone_branch_report as report


def sample():
    t = np.arange(73 * 4 * 9, dtype=np.int64).reshape(73, 4, 9)
    scores = {
        a: -np.arange(73 * 16, dtype=np.float64).reshape(73, 4, 4) - i
        for i, a in enumerate(report.ARMS)
    }
    paths = {a: np.full((73, 4, 9), i, dtype=np.int64) for i, a in enumerate(report.ARMS)}
    keys = {
        "order": np.tile([1, 3, 2, 0], (73, 1)),
        "components": np.arange(73, dtype=np.int64) % 59,
    }
    return t, scores, paths, keys


def test_permutation_axes():
    t, scores, paths, keys = sample()
    a, b, c, d = report.restore_columns(t, scores, paths, keys)
    assert b is paths
    assert np.array_equal(c, t[:, [3, 0, 2, 1], :])
    assert np.array_equal(d, keys["components"])
    for name in report.ARMS:
        assert np.array_equal(a[name], scores[name][:, :, [3, 0, 2, 1]])


@pytest.mark.parametrize(
    "change", ["extra", "missing", "components", "shape", "dtype", "order", "paths", "scores"]
)
def test_incomplete_key(change):
    t, scores, paths, keys = sample()
    if change == "extra":
        keys["feature"] = t
    elif change == "missing":
        del keys["components"]
    elif change == "components":
        keys["components"][:] = 7
    elif change == "shape":
        keys["components"] = keys["components"][:, None]
    elif change == "dtype":
        keys["components"] = keys["components"].astype(np.float32)
    elif change == "order":
        keys["order"][7] = [0, 2, 2, 3]
    elif change == "paths":
        paths["unknown"] = t
    else:
        del scores["context"]
    with pytest.raises(ValueError):
        report.restore_columns(t, scores, paths, keys)


def test_rollout_summary():
    _, _, paths, _ = sample()
    paths["branch"][:] = paths["context"]
    paths["branch"][2, 1, 5] = 4
    paths["rotated"][:] = paths["context"]
    paths["rotated"][2, 1, 3] = 2
    paths["rotated"][4, 2, 2] = 3
    observed = report.changes(paths)
    assert observed["branch"] == {"changed": 1, "queries": 1, "first": {"5": 1}}
    assert observed["rotated"] == {"changed": 2, "queries": 2, "first": {"2": 1, "3": 1}}


def test_seal_no_order():
    with tempfile.TemporaryDirectory() as temp:
        record = Path(temp) / "seal.json"
        answer = Path(temp) / "answer.json"
        with (
            patch.object(report, "PRED", record),
            patch.object(report, "RESULT", answer),
            patch.object(report, "checked", return_value=({"job": "a"}, None)),
            patch.object(report, "restore_columns", side_effect=AssertionError),
        ):
            report.freeze("a")
            assert json.loads(record.read_bytes()) == {"job": "a"}
            with pytest.raises(FileExistsError):
                report.freeze("a")
            record.unlink()
            answer.write_bytes(b"{}")
            with pytest.raises(FileExistsError):
                report.freeze("a")


def test_scores_blocked_before_seal(tmp_path):
    with (
        patch.object(report, "PRED", tmp_path / "no"),
        patch.object(report, "checked", side_effect=AssertionError),
        pytest.raises(FileNotFoundError),
    ):
        report.score()


def test_replay_change_rejected():
    with tempfile.TemporaryDirectory() as temp:
        record = Path(temp) / "seal.json"
        record.write_bytes(b'{"job":"a","total":100}')
        with (
            patch.object(report, "PRED", record),
            patch.object(report, "checked", return_value=({"job": "a", "total": 101}, None)),
            patch.object(report, "digest", return_value="a"),
            patch.object(report, "alignment", side_effect=AssertionError),
            pytest.raises(ValueError, match="prediction"),
        ):
            report.score()
