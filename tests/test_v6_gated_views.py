import copy

import numpy as np
import pytest

from scripts import v6_gated_views as fit


def setup_panel():
    rng = np.random.default_rng(88)
    codes = np.repeat([6, 7, 8], 16).astype(np.int32)
    train = np.tile(np.arange(16) < 12, 3)
    actors = np.arange(48) // 4
    votes = np.eye(8, dtype=np.float32)[np.arange(48) % 5] * 0.85
    votes[:, 3] += 0.15
    history = fit.prior.ref.schedules(codes[~train], actors[~train], [4, 5])
    inputs = {"classes": codes, "votes": votes, "actor": actors, "history": history, "train": train}
    projected = [
        {k: rng.normal(size=(48, 4)).astype(np.float32) for k in fit.pool.WIDTHS} for _ in range(2)
    ]
    return inputs, projected


def test_same_selection_and_development_seeds():
    assert fit.design() == fit.prior.CFG
    assert fit.SEEDS == fit.prior.SEEDS
    assert len(fit.ARMS) == 7
    for arm in fit.ARMS:
        paths = {fit.case(arm, i, seed, {})[0] for seed in fit.SEEDS for i in range(2)}
        assert len(paths) == 6
        assert all(fit.pool.ROOT in path.parents for path in paths)


@pytest.mark.parametrize(
    "arm,index,seed", [("no", 0, 0), ("raw", -1, 0), ("gated", 2, 0), ("late", 1, 1)]
)
def test_unregistered_configuration(arm, index, seed):
    with pytest.raises(ValueError):
        fit.case(arm, index, fit.SEEDS[0] if not seed else -1, {})


def test_gate_all_dev_fits_before_held_data(tmp_path, monkeypatch):
    monkeypatch.setattr(fit.pool, "FIT", tmp_path / "fit.json")
    with pytest.raises(ValueError):
        fit.predictions({}, True)
    fit.pool.FIT.touch()
    with pytest.raises(ValueError):
        fit.training("gated")


@pytest.fixture
def trained(tmp_path, monkeypatch):
    monkeypatch.setattr(fit.pool, "ROOT", tmp_path)
    raw, proj = setup_panel()
    cfg = fit.CFG | {"rank": 4, "hidden": 7, "fusion": 8, "epochs": 2, "batch": 7}
    stamp = {"test": "sparse"}
    with pytest.raises(ValueError):
        fit.calibrate("gated", proj, raw, stamp, False, cfg)
    models = fit.calibrate("gated", proj, raw, stamp, True, cfg)
    assert fit.calibrate("gated", proj, raw, stamp, False, cfg) == models
    with pytest.raises(ValueError):
        fit.calibrate("gated", proj, raw, {"test": "new"}, True, cfg)
    schedule = np.full((2, 48, fit.prior.ref.HISTORY), -1, np.int32)
    part = {"self": schedule, "foreign": schedule.copy()}
    return cfg, stamp, proj, part, models


def test_new_model_round_trip_and_interventions(trained, tmp_path):
    cfg, stamp, proj, part, model = trained
    z = fit.predict("gated", proj, part, model, stamp, cfg)
    assert z.shape == (3, 4, 2, 48, 8)
    np.testing.assert_array_equal(z[:, 0], z[:, 2])
    np.testing.assert_array_equal(z[:, 1], z[:, 2])
    assert np.any(z[:, 3] != z[:, 2])
    path = tmp_path / "estimate.npz"
    assert fit.seal(path, stamp, z, True) == fit.seal(path, stamp, z, False)
    for bad in [z.astype(np.float16), z[:2], z[:, :3], z[..., 1:], z * float("nan"), z + 0.1]:
        with pytest.raises(ValueError):
            fit.seal(path, stamp, bad, False)
    for field in ("file", "inverse_temperature", "seed", "score", "epoch", "trace"):
        changed = copy.deepcopy(model)
        changed["cases"][model["selected"]][0][field] = "foo"
        with pytest.raises(ValueError):
            fit.predict("gated", proj, part, changed, stamp, cfg)
    with pytest.raises(ValueError):
        fit.predict("gated", proj, part, model | {"selected": 1 - model["selected"]}, stamp, cfg)
    with pytest.raises(ValueError):
        fit.predict("gated", proj[:1], part, model, stamp, cfg)
