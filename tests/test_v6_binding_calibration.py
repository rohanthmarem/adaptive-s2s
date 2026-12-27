import numpy as np
import pytest

from scripts import v6_binding_calibration as study


def grid(*rows):
    x = np.array(rows, dtype=float)
    return np.stack((x, np.zeros_like(x)), -1)


def test_independent_subtraction_reverses_sign_only_for_second_order():
    voice = grid((12, 8), (8, 12))
    ref = grid((10, 10), (10, 10))
    np.testing.assert_array_equal(study.margins(voice, ref), [[2, 2], [-2, -2]])
    brute = study.margins(voice)
    assert np.all(brute[:, 0] > 0)
    assert np.all(brute[:, 1] < 0)
    for i in range(2):
        np.testing.assert_array_equal(
            study.margins(voice, ref)[i], study.margins(voice[i : i + 1], ref[i : i + 1])[0]
        )


def test_ties_never_credit_and_no_pairwise_label_assignment():
    case = np.array([[2.0, 2], [1, 1], [0, 0], [-2, -2], [-1, -1], [4.0, -4]])
    flags = study.assess(case, np.array([[0, 1], [2, 3], [4, 5]]))
    assert not flags["strict"].any()
    assert not flags["averaged"].any()
    assert not flags["reversed"].any()
    assert sum(flags["hits"]) == 5


def test_adverse_and_true_readings_and_order_pooling():
    case = np.array([[2.0, 2], [-2, -2], [-1, -1], [3, 1], [2, -1], [-1, -3]])
    out = study.assess(case, np.arange(6).reshape(-1, 2))
    np.testing.assert_array_equal(out["strict"], [1, 0, 0])
    np.testing.assert_array_equal(out["averaged"], [1, 0, 1])
    np.testing.assert_array_equal(out["reversed"], [0, 1, 0])
    np.testing.assert_array_equal(out["hits"], [4, 0, 3])


def test_reject_changing_the_denominator_or_nonfinite_values():
    voice = grid((2, -2), (-1, 1))
    with pytest.raises(ValueError):
        study.margins(voice, voice[:1])
    with pytest.raises(ValueError):
        study.margins(voice * float("nan"))
    for pairs in ([[0, 0]], [[0, 1], [1, 0]], [[-1, 1]], [[0, 2]], [[0.0, 1.0]]):
        with pytest.raises(ValueError):
            study.assess(study.margins(voice), np.array(pairs))
