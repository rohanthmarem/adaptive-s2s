import numpy as np
import pytest

from scripts import v6_rhap_score as score
from scripts.v6_rhapsodie import Word


def turn(bits, lengths=None):
    return [
        Word(i, i + d, "euh" if i == 0 else "non", "L1", (False, False, bool(b)), 1)
        for i, (b, d) in enumerate(
            zip(bits, lengths or [0.15] * len(bits), strict=True)
        )
    ]


def test_human_metrics_count_exact_and_close_pairs_once():
    words = turn([1, 0, 1, 0, 1], [0.2, 0.1, 0.12, 0.15, 0.41])
    result = score.audit(words, {"model": np.array([0.8, 0.1, 0.1, 0.2, 0.95])})
    assert result["pairs"] == 2
    assert result["close"] == 1
    assert result["within_25"]["model"] == 0.5
    assert result["matched"]["model"] == 0.75
    assert result["exclude_euh"]["model"] == 0.75
    assert result["confident"]["model"] == [2, 2]
    with pytest.raises(ValueError):
        score.audit(words, {"model": np.ones(4)})


def test_half_rotation_keeps_recording_boundaries_and_timing():
    t = np.array([[1, 2], [3, 4], [5, 6]])
    h = np.array([[7], [8], [9]])
    x = score.combine(t, h, True)
    np.testing.assert_array_equal(x[:, :2], t)
    np.testing.assert_array_equal(x[:, 2], [9, 7, 8])
    with pytest.raises(ValueError):
        score.combine(t, h[:1], True)


def test_paired_inference_and_uncertain_recordings():
    rows = [
        score.audit(
            turn([1, 0]), {"base": np.array([0.2, 0.3]), "future": np.array([0.8, 0.3])}
        ),
        score.audit(
            turn([1, 1]), {"base": np.array([0.2, 0.1]), "future": np.array([0.1, 0.1])}
        ),
    ]
    summary = score.compare(rows, "all", "future", "base")
    assert summary["recordings"] == 1
    assert summary["ci95"] == [0.5, 0.5]
    assert score.compare(rows, "matched", "future", "base") == {"recordings": 0}
    assert score.alerts(rows, "base")["precision"] is None
    assert score.alerts(rows, "future")["recall"] == pytest.approx(1 / 3)


def test_test_truth_cannot_change_training_or_prediction(monkeypatch):
    train = {"a": turn([0, 1]), "b": turn([0, 0, 1])}
    timing = {"a": np.ones((2, 1)), "b": np.zeros((3, 1)), "x": np.array([[1], [2]])}
    hidden = {k: 2 * v for k, v in timing.items()}
    seen = []

    class Fixed:
        def predict_proba(self, matrix):
            p = matrix[:, 1] * 0.01
            return np.column_stack((1 - p, p))

    def fit(x, y):
        seen.append((x.tolist(), y.tolist()))
        return Fixed()

    monkeypatch.setattr(score, "train_model", fit)
    for bits in ([1, 1], [0, 0]):
        predictions = {"x": {}}
        score.predict(train, {"x": turn(bits)}, timing, hidden, "joint", predictions)
        np.testing.assert_array_equal(predictions["x"]["joint"], [0.02, 0.04])
        np.testing.assert_array_equal(predictions["x"]["joint_rotated"], [0.04, 0.02])
    assert seen[0] == seen[1]
    assert seen[0][1] == [False, True, False, False, True]
