import numpy as np
import pytest
import torch

from scripts import v6_language_depth_probe as probe


def toy():
    g = np.repeat(np.arange(10), 4)
    X = np.random.default_rng(7).normal(size=(len(g), 12)).astype(np.float32)
    y = np.tile(np.arange(4), 10)
    return {"small": X}, y, g


def test_refit_exact_arm_and_order_independence(monkeypatch):
    views, y, g = toy()
    monkeypatch.setitem(probe.fit.RECIPE, "epochs", 2)
    monkeypatch.setattr(probe, "RANK", 4)
    args = views, y, g, "anchor", "speaker", 133
    a = probe.predict(*args)
    torch.manual_seed(1342)
    b = probe.predict(*args, first=True)
    probe.validate(a, y, g, "speaker", 133)
    probe.check_replay(a, b)
    assert a["probs"].shape == (40, 4)
    assert len(b["probs"]) == 4
    b["probs"][0] = b["probs"][0, ::-1]
    with pytest.raises(ValueError):
        probe.check_replay(a, b)


def test_geometry_does_not_read_validation_and_test_rows(monkeypatch):
    views, _, g = toy()
    monkeypatch.setattr(probe, "RANK", 4)
    train, valid, test = next(probe.data.folds(g, 133, "speaker"))
    before = probe.geometry(views, "anchor", train)
    views["small"][np.r_[valid, test]] += 100
    after = probe.geometry(views, "anchor", train)
    assert torch.equal(
        before.batch(torch.tensor(train))[0], after.batch(torch.tensor(train))[0]
    )
    assert not torch.equal(
        before.batch(torch.tensor(test))[0], after.batch(torch.tensor(test))[0]
    )


@pytest.mark.parametrize("field", ["held", "probs", "fit"])
def test_measurement_rejects_unordered_or_broken_parts(field):
    _, y, g = toy()
    folds = list(probe.data.folds(g, 323, "speaker"))
    result = {
        "held": np.concatenate([test for _, _, test in folds]),
        "fit": np.array([[1, 2, len(valid), len(test)] for _, valid, test in folds]),
        "probs": np.full((len(y), 4), 0.25, np.float32),
    }
    probe.validate(result, y, g, "speaker", 323)
    result[field][0] = -1
    with pytest.raises(ValueError):
        probe.validate(result, y, g, "speaker", 323)


def test_aggregate_uses_all_repeats_and_same_people_in_the_pair():
    y = np.array([0, 0, 0, 0, 1, 1])
    g = np.array(["A", "A", "B", "B", "B", "C"])
    a = np.stack((y, y))
    b = a.copy()
    b[:, 0] = 1
    b[0, -1] = 0
    report = probe.metrics(y, b, g)
    assert report["mean"]["UA"] == pytest.approx(0.75)
    change = probe.contrast(y, g, a, b)
    assert change["gain"] == pytest.approx(0.25)
    assert change["wins"] == 2 and change["ties"] == 1
    assert change["min_seed"] == pytest.approx(0.125)
    assert 0 < change["resampled"]["valid"] < 10000
    reverse = probe.contrast(y, g, b, a)
    assert reverse["low"] == pytest.approx(-change["high"])
    assert reverse["resampled"]["high"] == pytest.approx(-change["resampled"]["low"])


def test_one_way_depth_or_clean_clip_gain_cannot_pass():
    cols = ["gated", "wide", "teacher", "earlier", "late"]
    results = {
        k: {"gain": 0.03, "WA_gain": 0.0, "low": 0.001, "resampled": {"low": 0.002}}
        for k in cols
    }
    assert probe.passes(results)
    results["late"]["low"] = -1e-4
    assert not probe.passes(results)
    results["late"]["low"] = 0.001
    results["wide"]["WA_gain"] = -0.001
    assert not probe.passes(results)


def test_complete_seed_ids_are_part_of_the_experiment():
    keys = list(probe.partitions())
    assert len(keys) == len(set(keys)) == 200
    assert {arm for _, arm, _, _ in keys} == set(probe.ARMS)
