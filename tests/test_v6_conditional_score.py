from copy import deepcopy

import numpy as np
import pytest

from scripts import v6_conditional_score as score


def eligible():
    row = {
        "open": {"delta": 0.05, "seed": [0.02, 0.06, 0.07], "exact_p": 0.03125},
        "accuracy": {"delta": -0.02},
    }
    comparisons = {k: deepcopy(row) for k in ("mv_wide", "guided_medium232", "speech", "continued")}
    listener = {k: {"equal_domain": {"listener_ce": {"delta": 0.01}}} for k in comparisons}
    return comparisons, listener


def test_passing_width_requires_both_smaller_control_branches():
    rows, listener = eligible()
    assert score.gate(rows, listener) == {"primary": True, "width": True}
    for name in ("speech", "continued"):
        changed = deepcopy(rows)
        changed[name]["open"]["delta"] = 0.049999
        assert score.gate(changed, listener) == {"primary": True, "width": False}
        changed = deepcopy(listener)
        changed[name]["equal_domain"]["listener_ce"]["delta"] = 0.010001
        assert not score.gate(rows, changed)["width"]


@pytest.mark.parametrize(
    "part,metric,value",
    [
        ("open", "seed", [0.11, 0, 0.04]),
        ("open", "exact_p", 0.0625),
        ("open", "delta", 0.049),
        ("accuracy", "delta", -0.02001),
    ],
)
def test_primary_rejects_missing_gain_or_significance(part, metric, value):
    rows, listener = eligible()
    rows["mv_wide"][part][metric] = value
    assert score.gate(rows, listener) == {"primary": False, "width": False}


def test_primary_preserves_original_ten_million_scores_and_listener_margin():
    rows, listener = eligible()
    listener["mv_wide"]["equal_domain"]["listener_ce"]["delta"] = 0.011
    assert not score.gate(rows, listener)["primary"]
    rows, listener = eligible()
    rows["guided_medium232"]["open"]["delta"] = -0.02
    assert not score.gate(rows, listener)["primary"]
    del rows["guided_medium232"]
    with pytest.raises(ValueError):
        score.gate(rows, listener)


def test_talker_draws_never_count_as_new_people():
    actors = np.repeat(np.arange(6), 4)
    y = np.tile(np.arange(4), 6)
    x = np.zeros((3, 8, 24, 8), "f")
    x[:, :, np.arange(24), score.grader.CLASSES[y]] = 1
    z = x.copy()
    z[..., 4] = 2
    a = score.grader.metrics(x, y)
    b = score.grader.metrics(z, y)
    contrast = score.compare(a, b, actors)
    assert contrast["open"]["delta"] == 1.0
    assert contrast["accuracy"]["delta"] == 0.0
    assert contrast["open"]["exact_p"] == 0.03125
    assert len(contrast["open"]["delta_by_talker"]) == 6


def test_loaded_predictions_must_match_hash_shape_type_and_schema(tmp_path):
    path = tmp_path / "part.npz"
    arr = np.zeros((3, 4, 2, 24, 8), dtype="f")
    np.savez(path, logits=arr)
    seal = {"shape": list(arr.shape), "sha": score.digest(path)}
    np.testing.assert_array_equal(score.read(path, seal), arr)
    for change in ({"sha": "other"}, {"shape": [0]}):
        with pytest.raises(ValueError):
            score.read(path, seal | change)
    for bad in (
        {"logits": arr.astype(int)},
        {"logits": arr * np.nan},
        {"logits": arr, "keys": arr},
    ):
        np.savez(path, **bad)
        with pytest.raises(ValueError):
            score.read(path, seal | {"sha": score.digest(path)})
