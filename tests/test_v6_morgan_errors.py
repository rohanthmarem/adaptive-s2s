import numpy as np
import pytest

from scripts import v6_morgan_errors as err


def predictions():
    n = 2
    labels = np.tile(np.arange(4), n)
    scores = np.full((n, 2, len(labels), 8), -5.0)
    scores[:, :, np.arange(len(labels)), err.CLASSES[labels]] = 1.0
    return scores, labels


def test_separates_lost_targets_from_all_outside_predictions():
    x, y = predictions()
    x[:, :, 7, 4] = 3
    x[1, 0, 2, 0] = 4
    x[1, 0, 2, 1] = 5
    result = err.confusion(x, y)
    assert result["open_hits"] == [8, 8, 7, 4]
    assert result["closed_hits"] == [8, 8, 7, 8]
    assert result["displaced"][3] == [0, 0, 0, 0, 4, 0, 0, 0]
    assert sum(result["displaced"][2]) == 0
    assert result["matrix"][2][1] == 1
    assert sum(sum(row) for row in result["matrix"]) == 32
    assert result["clips"] == 8
    assert result["calm_outranks_neutral"] == 0.5


def test_decomposition_is_additive_and_uses_equal_delivery_mass():
    x, y = predictions()
    z = x.copy()
    z[:, :, 3, 4] = 3
    z[:, :, 7, 1] = 4
    z[0, :, 1, 0] = 4
    got = err.delta(err.confusion(z, y), err.confusion(x, y))
    assert got["open"] == -10 / 32
    assert got["closed"] == -2 / 32
    assert got["by_intention"] == [0, -2 / 32, 0, -8 / 32]
    assert got["displacement_penalty"] == [0, 4 / 32, 0, 0, 4 / 32, 0, 0, 0]
    assert got["closed"] - sum(got["displacement_penalty"]) == got["open"]


def test_preserve_ties_and_check_primary_scope():
    x, y = predictions()
    x[:, :, 3, 4] = 1
    got = err.confusion(x, y)
    assert got["calm_outranks_neutral"] == 0.75
    assert got["open_hits"][3] == 4
    err.reconcile(got, {"accuracy": 1, "open": 0.875})
    with pytest.raises(ValueError):
        err.reconcile(got, {"accuracy": 0.99, "open": 0.875})
    with pytest.raises(ValueError):
        err.delta(got, err.confusion(x[0:1], y))


def test_reject_bad_scores_and_missing_intentions():
    x, y = predictions()
    for bad in (x[..., :-1], x * np.nan, x.astype(int), x[0], x[:, :, :0]):
        with pytest.raises(ValueError):
            err.confusion(bad, y)
    for wrong in (y * 0, y + 1, y.astype(float), np.array([0, 1, 2, 3, 3, 3, 3, 3])):
        with pytest.raises(ValueError):
            err.confusion(x, wrong)
