import numpy as np
import pytest

from scripts.v6_coraa_score import contrasts, predict


def test_excluding_the_entire_recording_is_required_for_every_test_score():
    keys = np.array(["x", "x", "y", "y", "z", "z", "x", "x", "u"])
    held = np.arange(len(keys)) >= 6
    y = np.arange(len(keys)) % 2
    x = np.arange(9.0)[:, None]
    folds = []

    def record(train, target, test):
        folds.append((train[:, 0].tolist(), target.tolist(), test[:, 0].tolist()))
        return test[:, 0] * 0.1

    np.testing.assert_allclose(predict(x, y, keys, held, record), [0.6, 0.7, 0.8])
    assert folds == [
        ([0, 1, 2, 3, 4, 5], [0, 1, 0, 1, 0, 1], [8]),
        ([2, 3, 4, 5], [0, 1, 0, 1], [6, 7]),
    ]
    y[held] = 1 - y[held]
    predict(x, y, keys, held, record)
    assert folds[:2] == folds[2:]
    with pytest.raises(ValueError):
        predict(x, np.zeros_like(y), keys, held, record)


def test_within_source_concordance_weights_recordings_not_pairs():
    y = np.array([0, 0, 1, 1, 0, 1, 1, 1])
    groups = np.array(["x", "x", "x", "x", "y", "y", "z", "z"])
    samples = np.array([100, 270, 120, 300, 100, 121, 100, 100])
    scores = {"new": np.array([0.4, 0.5, 0.7, 0.8, 0.8, 0.2, 0.8, 0.1]), "v5": np.ones(8)}
    all_pairs = contrasts(scores, y, groups, samples)
    assert (all_pairs["groups"], all_pairs["pairs"]) == (2, 5)
    assert all_pairs["mean"] == {"new": 0.5, "v5": 0.5}
    assert all_pairs["vs_v5"]["new"]["delta"] == 0
    assert all_pairs["vs_v5"]["new"]["ci95"] == [-0.5, 0.5]
    near = contrasts(scores, y, groups, samples, matched=True)
    assert (near["groups"], near["pairs"]) == (1, 2)
    assert near["mean"] == {"new": 1.0, "v5": 0.5}
    assert near["vs_v5"]["new"]["ci95"] is None
    assert contrasts(scores, np.zeros(8), groups, samples) is None
