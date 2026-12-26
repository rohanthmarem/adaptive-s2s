import numpy as np
import pytest

from scripts.v6_nv_report import compare, join, validate


def example():
    n = [8, 28, 7]
    groups = np.repeat([11, 12, 13], n)
    x = np.concatenate([np.arange(k, dtype=np.float32) for k in n])[:, None]
    y = np.hstack((x, -x, 2 * x))
    opposite = np.where(groups[:, None] == 12, -y, y)
    return y, groups, {"expand18": y, "partial12": opposite, "constant": np.zeros_like(y)}


def test_weight_recordings_equally_and_do_not_drop_flat_models():
    actual, groups, pred = example()
    result = compare(actual, groups, pred, minimum=8, primary=["expand18", "partial12"], draws=100)
    assert result["documents"] == 2
    assert result["clips"] == len(groups)
    assert result["arms"]["expand18"]["score"] == pytest.approx(1)
    assert result["arms"]["partial12"]["score"] == pytest.approx(0)
    assert result["arms"]["constant"]["score"] == 0
    assert result["primary"]["delta"] == 1
    assert result["primary"]["paired95"] == [0.0, 2.0]
    assert result["arms"]["partial12"]["pooled"][1] < 0
    assert result == compare(actual, groups, pred, minimum=8, primary=["expand18", "partial12"], draws=100)
    with pytest.raises(ValueError):
        compare(actual, groups, {"foo": actual[:-1]}, 8, ["foo", "bar"], 100)


def test_report_rejects_reordered_partitions_and_repeated_arms():
    data, outputs = {}, {}
    join(data, outputs, "digest", {"m": (1.0, 2.0)})
    with pytest.raises(ValueError, match="repeat"):
        join(data, outputs, "digest", {"m": (1.0, 2.0)})
    with pytest.raises(ValueError, match="partition"):
        join(data, outputs, "other", {"new": (1.0, 2.0)})


def test_verify_selection_epoch_checks_report_scores_and_recipe():
    scores = [.2, .5, .3]
    report = {"epoch": 2, "best": .5, "curve": [
        {"epoch": i, "step": 8 * i, "dev": {"score": y}} for i, y in enumerate(scores, 1)],
        "total_steps": 24, "reload_error": 0., "request": "id"}
    validate(report, "id", 3, 8, .5)
    for key, value in (("epoch", 1), ("reload_error", .01), ("total_steps", 23), ("request", "off")):
        with pytest.raises(ValueError):
            validate(report | {key: value}, "id", 3, 8, .5)
    with pytest.raises(ValueError):
        validate(report, "id", 3, 8, .51)
