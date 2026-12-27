import numpy as np
import pytest

from scripts import v6_language_score as score


def test_oof_scoring_does_not_average_incomplete_class_folds():
    truth = np.array([0, 0, 1, 1, 1, 1])
    guess = np.array([0, 1, 1, 1, 1, 1])
    metrics = score.stats(truth, guess, np.array([4, 4, 7, 7, 7, 7]))
    assert metrics["WA"] == pytest.approx(5 / 6)
    assert metrics["UA"] == pytest.approx(0.75)
    assert metrics["WF1"] == pytest.approx((2 * 2 / 3 + 4 * 8 / 9) / 6)
    assert metrics["macro_speaker_WA"] == pytest.approx(0.75)


def test_cluster_counts_preserve_speaker_size_and_leave_one_out():
    actors = np.array([1, 1, 1, 2])
    gain = score.paired(np.array([1, 1, 1, -1]), actors)
    assert gain["delta"] == 0.5
    assert gain["macro_speaker"] == 0
    assert gain["ci"] == [-1.0, 1.0]
    assert gain["drop_one_range"] == [-1.0, 1.0]
    assert gain["wins"] == gain["losses"] == 1


def test_each_fit_record_must_match_expected_fold_order_and_support():
    rng = np.random.default_rng(3)
    rows = np.arange(50)
    splits = [(rows[10:], rows[5:10], rows[:5])]
    x = {
        "probs": np.eye(4)[rng.integers(0, 4, 5)],
        "held": rows[:5],
        "fit": np.array([[3, 5, 5, 5]]),
    }
    score.check(x, splits, 4)
    for key, value in [
        ("held", rows[1:6]),
        ("fit", np.array([[101, 5, 5, 5]])),
        ("fit", np.array([[100, 6, 5, 5]])),
        ("probs", np.ones((5, 4))),
    ]:
        with pytest.raises(ValueError):
            score.check(x | {key: value}, splits, 4)
    with pytest.raises(ValueError):
        score.check(x, splits, 4, 5)
