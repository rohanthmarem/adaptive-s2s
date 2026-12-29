import numpy as np
import pytest

from scripts import v6_gated_morgan_score as scoring


def contrasts():
    return {
        k: {"passes": True, "delta": 0.04, "secondary": {"open": {"delta": 0.001}}}
        for k in scoring.CFG["comparisons"]
    }


def test_require_both_decisions_for_any_primary_result():
    values = contrasts()
    g = scoring.gate(values)
    assert g["passed"] and g["history"] and g["depth"] and g["adaptation"]
    assert not g["causal_scale"]
    for name, claim in (
        ("shallow", "depth"),
        ("raw", "adaptation"),
        ("foreign", "history"),
        ("empty", "history"),
    ):
        rows = contrasts()
        rows[name]["passes"] = False
        out = scoring.gate(rows)
        assert not out[claim] and out["passed"]
    for key in ("guided_medium232", "mv_speech", "mv_small"):
        values[key]["passes"] = False
    assert scoring.gate(values)["passed"]
    values["mv_wide"]["secondary"]["open"]["delta"] = 0.0
    assert scoring.gate(values)["passed"]
    values["mv_wide"]["secondary"]["open"]["delta"] = -0.0000001
    r = scoring.gate(values)
    assert not r["passed"] and not r["history"] and r["restricted"]
    values["mv_wide"]["secondary"]["open"]["delta"] = 0.01
    values["mv_wide"]["passes"] = False
    assert not scoring.gate(values)["passed"]


@pytest.mark.parametrize("change", ["extra", "missing", "nonfinite", "type"])
def test_require_all_paired_contrasts(change):
    rows = contrasts()
    if change == "extra":
        rows["new"] = rows["empty"]
    if change == "missing":
        del rows["repeated_current"]
    if change == "nonfinite":
        rows["mv_small"]["secondary"]["open"]["delta"] = np.nan
    if change == "type":
        rows["shallow"]["passes"] = 1
    with pytest.raises(ValueError):
        scoring.gate(rows)


def test_unrestricted_confusion_meter_counts_seeds_and_schedules_once_each():
    labels = np.tile(np.arange(4), 6)
    targets = scoring.prior.CLASSES[labels]
    values = np.zeros((3, 8, 24, 8), np.float32)
    values[:, :, np.arange(24), targets] = 1
    values[:, :, labels == 3, 4] = 2
    original = scoring.prior.metrics(values, labels)
    assert original["accuracy"].all() and original["open"].mean() == 0.75
    out = scoring.unrestricted(values, labels)
    counts = np.asarray(out["counts"])
    assert counts.shape == (4, 8) and counts.sum() == 24 * 3 * 8
    assert counts[3, 4] == 144 and counts[3, 6] == 0
    assert out["accuracy"] == [1.0, 1.0, 1.0, 0.0]
    assert out["mean"] == 0.75
    assert np.array_equal(out["indices"], [0, 3, 5, 6])
    tied = scoring.unrestricted(np.zeros_like(values), labels)
    assert tied["accuracy"] == [1.0, 0.0, 0.0, 0.0]
    for x, y in (
        (values[:2], labels),
        (values[:, :1], labels),
        (values, labels[:-1]),
        (values, labels + 1),
        (values * np.nan, labels),
        (values, np.zeros_like(labels)),
    ):
        with pytest.raises(ValueError):
            scoring.unrestricted(x, y)


def test_replayed_prior_numbers_include_static_and_all_schedules():
    baseline = {
        "models": {
            k: {
                c: {"accuracy": 0.3, "by_seed": [0.1, 0.3, 0.5]}
                for c in scoring.study.legacy.CONTROLS
            }
            for k in scoring.study.legacy.model_names()
        }
    }
    new = {k: v for k, v in baseline["models"].items()} | {
        arm: {} for arm in scoring.study.fit.ARMS
    }
    scoring.check_baseline(baseline, new)
    for change in ({}, new | {"mv_wide": {}}, new | {"wide_delta": {"self": {"accuracy": 0.301}}}):
        with pytest.raises(ValueError):
            scoring.check_baseline(baseline, change)
