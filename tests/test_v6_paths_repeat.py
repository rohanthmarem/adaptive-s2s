import numpy as np
import pytest

from scripts import v6_paths_repeat as repeat


def test_reverse_standardization_and_compare_to_existing_cpu_outputs():
    pred = np.arange(30).reshape(10, 3) / 5.0
    receipt = {"center": [4, 3, 2], "scale": [1.0, 0.5, 2.0]}
    reference = pred * [1, 0.5, 2] + [4, 3, 2]
    actual, check = repeat.restore(
        {"partial12": pred, "fork": -pred}, receipt, reference
    )
    np.testing.assert_allclose(actual["fork"], -pred * [1, 0.5, 2] + [4, 3, 2])
    assert check["max"] < 1e-5
    with pytest.raises(ValueError):
        repeat.restore({"partial12": pred}, receipt, reference[::-1])
    with pytest.raises(ValueError):
        repeat.restore({"partial12": pred}, receipt | {"scale": [0, 1, 1]}, reference)


def test_report_compares_both_registered_and_parent_contrasts():
    rng = np.random.default_rng(7)
    y = rng.standard_normal((40, 3))
    groups = np.arange(40) // 10
    pred = {"partial12": -y, "serial": np.zeros_like(y), "fork": y, "joint": y}
    summary = repeat.comparisons(y, groups, pred)
    assert summary["primary"]["delta"] == pytest.approx(1.0)
    assert summary["contrasts_vs_partial12"]["fork"]["delta"] == pytest.approx(2.0)
    assert summary["contrasts_vs_partial12"]["joint"]["improved"] == 4
