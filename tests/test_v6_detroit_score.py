import numpy as np
import pytest

from scripts import v6_detroit_score as report


def test_comparison_equal_weights_independent_of_number_of_lines():
    def speaker(repeats, x):
        y = np.array([1, 0] * repeats)
        values = np.array([x, 0] * repeats)
        return report.subject(y, np.ones_like(y), {"test": values, "ref": -values})

    values = [speaker(1, 1.0), speaker(18, -1.0), None]
    summary = report.aggregate(values, [["test", "ref"]])
    assert summary["eligible"] == 2
    assert summary["pairs"] == 325
    assert summary["scores"]["test"]["matched"] == 0.5
    assert summary["contrasts"]["test_minus_ref"]["matched"]["delta"] == 0.0


def test_all_neutral_subjects_and_exact_duration_coverage():
    n = np.array([3, 5, 8])
    assert report.subject(np.array([1, 0, 0]), n, {"arm": n}) is None
    result = report.subject(np.array([1, 0, 0]), n + [1, 0, 0], {"arm": n})
    assert result["exact_pairs"] == 0
    assert result["scores"]["arm"]["exact"] is None
    assert report.aggregate([result], [])["exact_eligible"] == 0
    with pytest.raises(ValueError):
        report.aggregate([None], [])


def test_alerts_are_deduplicated_by_line_after_actual_confirmation():
    scores = np.array([0, 0.9, 1, 0, 1, 1, 0, 0, 1, 1, 0], dtype=float)
    intervals = np.array([[0, 4], [4, 8]])
    assert report.fired(scores, intervals, 0.8).tolist() == [True, True]
    assert report.fired(scores, intervals, None).tolist() == [False, False]
