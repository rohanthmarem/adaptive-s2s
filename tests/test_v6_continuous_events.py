import itertools

import numpy as np
import pytest

from scripts import v6_continuous_metrics as metrics


def test_runs_exclusive_offset_and_short_tail():
    assert metrics.spans([0, 1, 0, 1, 1, 0, 0, 1]).tolist() == [[1, 2], [3, 5], [7, 8]]
    assert metrics.spans([]).shape == (0, 2)
    assert metrics.spans([True, True]).tolist() == [[0, 2]]


def test_unknown_labels_are_silently_ignored_without_aiding_detection():
    y = np.array([0, 1, 1, 0, -1, -1, 0, 1, 0, 0])
    s = np.array([0, 0.9, 0.7, 0.8, 0.8, 0.95, 0, 0, 0.6, 0])
    stats = metrics.events(y, s, 0.5, collar=1, lag=2)
    assert stats["reference"] == 2 and stats["predicted"] == 2 and stats["matched"] == 2
    assert stats["delay_ticks"] == [3, 4]
    assert stats["valid"] == 8
    assert metrics.events(y, s, 0.5, collar=0, lag=2)["matched"] == 0
    assert metrics.events(y, s, 0.5, collar=1, lag=2, wall=True)["matched"] == 0


def test_non_causal_prediction_shift_is_separate_from_lag():
    x = np.arange(8, dtype=float)
    shifted, past = metrics.controls(x, 3)
    np.testing.assert_array_equal(past, [0, 0, 0, 0, 1, 2, 3, 4])
    np.testing.assert_array_equal(shifted, np.roll(x, 3))
    assert not np.shares_memory(past, x)


def test_maximum_ordered_matching_uses_each_event_once():
    pairs = metrics.match(np.array([[0, 1], [2, 4]]), np.array([[1, 2]]), 2)
    assert pairs == [(0, 0)]
    assert metrics.match(np.array([[0, 1], [2, 3]]), np.array([[0, 4], [3, 4]]), 1) == [
        (1, 1)
    ]


def test_all_small_assignments_match_exhaustive_search():
    patterns = [metrics.spans(x) for x in itertools.product([0, 1], repeat=5)]
    for ref, pred in itertools.product(patterns, repeat=2):
        cap = min(len(ref), len(pred))
        found = len(metrics.match(ref, pred, 1))
        for k in range(cap, -1, -1):
            if any(
                all(abs(ref[i] - pred[j]).max() <= 1 for i, j in zip(a, b, strict=True))
                for a in itertools.combinations(range(len(ref)), k)
                for b in itertools.permutations(range(len(pred)), k)
            ):
                assert found == k
                break


def test_operating_point_selects_by_f1_then_more_conservative():
    y = np.array([0, 0, 1, 1, 0, 0])
    s = np.array([0.01, 0.13, 0.6, 0.6, 0.1, 0.01])
    cut = metrics.tune([(y, s)], [0.05, 0.2, 0.5, 0.7], 0)
    assert cut == 0.5
    with pytest.raises(ValueError):
        metrics.tune([(y, np.full(6, np.nan))], [0.1], 2)


def test_reporting_counts_unmatched_predictions_and_silent_files():
    stats = [
        metrics.events(np.array([0, 0]), np.array([0.95, 0.9]), 0.5, 0, 0),
        metrics.events(np.array([1, 0]), np.array([0.8, 0]), 0.5, 0, 0),
    ]
    result = metrics.combine(stats)
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["recall"] == 1 and result["precision"] == 0.5
    assert result["false_per_minute"] == pytest.approx(60 / 0.32)
    assert result["median_alert_ms"] == 80


def test_uncertainty_is_sampled_at_team_level():
    d = metrics.paired([0.2, 0.7, 0.6, 0.5], [0.1, 0.5, 0.4, 0.3], seed=12, draws=2000)
    assert d["delta"] == pytest.approx(0.175)
    assert 0.1 <= d["interval"][0] <= d["delta"] <= d["interval"][1] <= 0.201
    assert d["wins"] == 4
    with pytest.raises(ValueError):
        metrics.paired([0.2, 0.5], [0.1], seed=1, draws=1)
