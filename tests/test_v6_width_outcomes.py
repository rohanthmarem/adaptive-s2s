import numpy as np
import pytest

from scripts import v6_width_outcomes as study


def test_phone_controls_hold_raw_cues_and_use_only_past_levels():
    groups = [np.array([0, 2]), np.array([1, 3, 4])]
    data = np.array([[0, 3, 1], [1, 2, 2], [2, 0, 5], [0, 3, 3], [1, 1, 2]], float)
    cues = np.arange(15).reshape(5, 3)
    merged, delayed = study.phone_features(data, groups, cues)
    np.testing.assert_array_equal(merged[:, :3], cues)
    np.testing.assert_array_equal(delayed[:, :3], cues)
    np.testing.assert_array_equal(merged[[0, 1], -3:], 0)
    np.testing.assert_array_equal(delayed[[0, 1], 3:], 0)
    np.testing.assert_array_equal(merged[4, -3:], data[4] - data[[1, 3]].mean(0))
    np.testing.assert_array_equal(delayed[[2, 3, 4], 3:], merged[[0, 1, 3], 3:])
    altered = data.copy()
    altered[4] += 1
    second, lag = study.phone_features(altered, groups, cues)
    np.testing.assert_array_equal(merged[:4], second[:4])
    np.testing.assert_array_equal(lag, delayed)


def test_width_outcome_comparison_changes_only_the_registered_axis():
    new = {
        "wide": np.array([[1, 2, 0], [4, 3, 7]], float),
        "continued": np.array([[0, 1, 0], [1, 4, 1]], float),
    }
    controls = {k: np.array([2.0, 0.0]) for k in ("words", "v5", "joint")}
    result = study.interview_features(new, controls, lambda a: a[::-1])
    np.testing.assert_array_equal(result["wide"], [1, 4])
    np.testing.assert_array_equal(result["wide_plus_words"], [3, 4])
    np.testing.assert_array_equal(result["continued_plus_words"], [2, 1])
    np.testing.assert_array_equal(result["misaligned_wide"], [4, 1])
    assert "wide" not in controls


def test_original_control_and_population_are_enforced():
    row = {"calls": 5, "pairs": 8, "arms": {"joint": {"score": 0.625}}}
    old = {"equal": row}
    study.verify(old, old, "calls", ["joint"])
    for changed in (
        row | {"pairs": 9},
        row | {"calls": 6},
        row | {"arms": {"joint": {"score": 0.629}}},
    ):
        with pytest.raises(ValueError):
            study.verify({"equal": changed}, old, "calls", ["joint"])
    with pytest.raises(ValueError):
        study.verify({}, old, "calls", ["joint"])
