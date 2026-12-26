import json

import pytest

from scripts import v6_map_report as report


def test_lock_rejects_nonfinite_missing_or_unordered_scores(tmp_path):
    path = tmp_path / "input.json"
    item = {
        "head": "head",
        "chunks": "chunks",
        "arm": "timing",
        "task": "target",
        "part": "test",
        "scores": {"a": 2.0, "b": -1.0},
    }
    path.write_text(json.dumps(item))
    assert (
        report.read_scores(path, "test", "target", "timing", ["a", "b"])["scores"]["a"]
        == 2.0
    )
    for scores in ({"a": 2.0}, {"a": 2.0, "b": float("nan")}, {"b": -1.0, "a": 2.0}):
        path.write_text(json.dumps({**item, "scores": scores}))
        with pytest.raises(ValueError):
            report.read_scores(path, "test", "target", "timing", ["a", "b"])


def test_selection_breaks_ties_with_duration_then_auc_and_ignores_controls():
    def value(a, b, c):
        return {
            "primary": {"rank_accuracy": a},
            "duration": {"rank_accuracy": b},
            "auc": c,
        }

    results = {
        "alpha157": value(0.8, 0.75, 0.9),
        "unit232": value(0.8, 0.8, 0.72),
        "medium232": value(0.8, 0.8, 0.9),
        "alpha157_random": value(1, 1, 1),
        "alpha157_exchanged": value(1, 1, 1),
    }
    assert report.select(results) == "medium232"
    results["alpha157"] = value(0.81, 0.7, 0.8)
    assert report.select(results) == "alpha157"
