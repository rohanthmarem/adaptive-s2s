import copy

import numpy as np
import pytest

from scripts import v6_deep_voice_reader as fit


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
    assert len(fit.ARMS) == 6
    for arm in fit.ARMS:
        paths = {fit.case(arm, i, seed, {})[0] for seed in fit.SEEDS for i in range(2)}
        assert len(paths) == 6
        assert all(fit.pool.ROOT in path.parents for path in paths)


@pytest.mark.parametrize(
    "arm,index,seed", [("no", 0, 0), ("raw", -1, 0), ("pair", 2, 0), ("earlier", 1, 1)]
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
        fit.training("pair")


@pytest.fixture
def trained(tmp_path, monkeypatch):
    monkeypatch.setattr(fit.pool, "ROOT", tmp_path)
    raw, proj = setup_panel()
    cfg = fit.CFG | {"rank": 4, "hidden": 7, "fusion": 8, "epochs": 2, "batch": 7}
    stamp = {"test": "sparse"}
    with pytest.raises(ValueError):
        fit.calibrate("pair", proj, raw, stamp, False, cfg)
    models = fit.calibrate("pair", proj, raw, stamp, True, cfg)
    assert fit.calibrate("pair", proj, raw, stamp, False, cfg) == models
    with pytest.raises(ValueError):
        fit.calibrate("pair", proj, raw, {"test": "new"}, True, cfg)
    schedule = np.full((2, 48, fit.prior.ref.HISTORY), -1, np.int32)
    part = {"self": schedule, "foreign": schedule.copy()}
    return cfg, stamp, proj, part, models


def test_selected_readers_reproduce_and_treat_empty_history_as_empty(trained):
    cfg, stamp, proj, part, model = trained
    z = fit.predict("pair", proj, part, model, stamp, cfg)
    assert z.shape == (3, 4, 2, 48, 8)
    np.testing.assert_array_equal(z[:, 0], z[:, 1])
    np.testing.assert_array_equal(z[:, 1], z[:, 2])
    assert np.any(z[:, 3] != z[:, 2])
    for field in ("seed", "file", "inverse_temperature", "epoch", "score", "trace"):
        changed = copy.deepcopy(model)
        changed["cases"][model["selected"]][0][field] = "bad"
        with pytest.raises(ValueError):
            fit.predict("pair", proj, part, changed, stamp, cfg)
    for variants in (proj[:1], proj + [proj[0]]):
        with pytest.raises(ValueError):
            fit.predict("pair", variants, part, model, stamp, cfg)
    with pytest.raises(ValueError):
        fit.predict("pair", proj, part, model | {"selected": 1 - model["selected"]}, stamp, cfg)


def test_only_upper_tap_changes():
    _, proj = setup_panel()
    values = proj[0]
    expected = np.concatenate([values[k] for k in fit.pool.REUSED], axis=1)
    for arm, last in zip(
        fit.ARMS, ["pair24", "acted24", "aligned24", "pair20", "acted20", "aligned20"], strict=True
    ):
        matrix = fit.join(values, arm, 4)
        np.testing.assert_array_equal(matrix[:, :16], expected)
        np.testing.assert_array_equal(matrix[:, 16:], values[last])
    for bad in (
        {"extra": expected},
        {"wf16": values["wf8"][:-1]},
        {"acted20": values["acted20"] * np.nan},
        {"pair20": values["pair20"].astype(np.float64)},
    ):
        with pytest.raises(ValueError):
            fit.join(values | bad, "pair", 4)
    with pytest.raises(ValueError):
        fit.join(values, "gated", 4)


def test_training_only_projection_provenance(monkeypatch, tmp_path):
    raw, projected = setup_panel()
    x = projected[0]
    prior = tmp_path / "frozen"
    monkeypatch.setattr(fit.pool, "ROOT", tmp_path / "fit")
    monkeypatch.setattr(fit.pool.prior, "ROOT", prior)
    source = {"backbone": "same"}
    mask = raw["train"]
    records = {}
    for key in fit.pool.REUSED:
        _, records[key] = fit.pca.basis(
            prior / "pca" / f"{key}.npz", x[key], mask, source | {"view": key}, True, 3
        )
    sealed = source | {"projection": records}
    monkeypatch.setattr(fit.baseline, "signature", lambda: source)
    monkeypatch.setattr(fit, "committed", lambda _: {"metadata": sealed})
    monkeypatch.setattr(fit.pool, "development", lambda: dict(x))
    a, _, receipts = fit.project(mask, {"job": 1}, True, 3)
    assert len(a) == 2 and all(receipts[k] == records[k] for k in fit.pool.REUSED)
    assert not (fit.pool.ROOT / "pca" / "wf8.npz").exists()
    for key in x:
        x[key][~mask] += 0.1
    b, _, again = fit.project(mask, {"job": 1}, False, 3)
    assert receipts == again
    for i, values in enumerate(b):
        for k, v in values.items():
            np.testing.assert_array_equal(v[mask], a[i][k][mask])
            assert not np.array_equal(v[~mask], a[i][k][~mask])
    x["wf16"][0, 0] += 0.01
    with pytest.raises(ValueError):
        fit.project(mask, {"job": 1}, False, 3)
