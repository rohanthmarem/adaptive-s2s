import copy

import numpy as np
import pytest

from scripts import v6_perceived_voice_reader as fit


def setup_panel():
    rng = np.random.default_rng(88)
    codes = np.repeat([6, 7, 8], 16).astype(np.int32)
    train = np.tile(np.arange(16) < 12, 3)
    actors = np.arange(48) // 4
    votes = np.eye(8, dtype=np.float32)[np.arange(48) % 5] * 0.85
    votes[:, 3] += 0.15
    history = fit.prior.ref.schedules(codes[~train], actors[~train], [4, 5])
    inputs = {
        "classes": codes,
        "votes": votes,
        "actor": actors,
        "history": history,
        "train": train,
    }
    projected = [
        {k: rng.normal(size=(48, 4)).astype(np.float32) for k in fit.pool.WIDTHS}
        for _ in range(2)
    ]
    return inputs, projected


def test_same_selection_and_development_seeds():
    assert fit.design() == fit.prior.CFG
    assert fit.SEEDS == fit.prior.SEEDS
    assert len(fit.ARMS) == 7
    for arm in fit.ARMS:
        if arm == "late":
            continue
        paths = {fit.case(arm, i, seed, {})[0] for seed in fit.SEEDS for i in range(2)}
        assert len(paths) == 6
        assert all(fit.pool.ROOT in path.parents for path in paths)


@pytest.mark.parametrize(
    "arm,index,seed",
    [("no", 0, 0), ("raw", -1, 0), ("contrast", 2, 0), ("earlier", 1, 1)],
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
        fit.training("contrast")


@pytest.fixture
def trained(tmp_path, monkeypatch):
    monkeypatch.setattr(fit.pool, "ROOT", tmp_path)
    raw, proj = setup_panel()
    cfg = fit.CFG | {"rank": 4, "hidden": 7, "fusion": 8, "epochs": 2, "batch": 7}
    stamp = {"test": "sparse"}
    with pytest.raises(ValueError):
        fit.calibrate("contrast", proj, raw, stamp, False, cfg)
    models = fit.calibrate("contrast", proj, raw, stamp, True, cfg)
    assert fit.calibrate("contrast", proj, raw, stamp, False, cfg) == models
    with pytest.raises(ValueError):
        fit.calibrate("contrast", proj, raw, {"test": "new"}, True, cfg)
    schedule = np.full((2, 48, fit.prior.ref.HISTORY), -1, np.int32)
    part = {"self": schedule, "foreign": schedule.copy()}
    return cfg, stamp, proj, part, models


def test_selected_readers_reproduce_and_treat_empty_history_as_empty(trained):
    cfg, stamp, proj, part, model = trained
    z = fit.predict("contrast", proj, part, model, stamp, cfg)
    assert z.shape == (3, 4, 2, 48, 8)
    np.testing.assert_array_equal(z[:, 0], z[:, 1])
    np.testing.assert_array_equal(z[:, 1], z[:, 2])
    assert np.any(z[:, 3] != z[:, 2])
    for field in ("seed", "file", "inverse_temperature", "epoch", "score", "trace"):
        changed = copy.deepcopy(model)
        changed["cases"][model["selected"]][0][field] = "bad"
        with pytest.raises(ValueError):
            fit.predict("contrast", proj, part, changed, stamp, cfg)
    for variants in (proj[:1], proj + [proj[0]]):
        with pytest.raises(ValueError):
            fit.predict("contrast", variants, part, model, stamp, cfg)
    with pytest.raises(ValueError):
        fit.predict(
            "contrast",
            proj,
            part,
            model | {"selected": 1 - model["selected"]},
            stamp,
            cfg,
        )


def test_only_upper_tap_changes():
    _, proj = setup_panel()
    values = proj[0]
    expected = np.concatenate(
        [values[k] for k in ["small", "wide_delta", "wf12", "wf16"]], axis=1
    )
    for arm, last in zip(
        [a for a in fit.ARMS if a != "late"],
        [
            "contrast24",
            "individual24",
            "assigned24",
            "scrambled24",
            "contrast20",
            "pair24",
        ],
        strict=True,
    ):
        matrix = fit.join(values, arm, 4)
        np.testing.assert_array_equal(matrix[:, :16], expected)
        np.testing.assert_array_equal(matrix[:, 16:], values[last])
    for bad in (
        {"extra": expected},
        {"wf16": values["wf8"][:-1]},
        {"contrast20": values["contrast20"] * np.nan},
        {"individual24": values["individual24"].astype(np.float64)},
    ):
        with pytest.raises(ValueError):
            fit.join(values | bad, "contrast", 4)
    with pytest.raises(ValueError):
        fit.join(values, "gated", 4)


def test_training_only_projection_provenance(monkeypatch, tmp_path):
    raw, projected = setup_panel()
    x = projected[0]
    prior = tmp_path / "frozen"
    monkeypatch.setattr(fit.pool, "ROOT", tmp_path / "fit")
    monkeypatch.setattr(fit.pool.prior, "ROOT", prior)
    deep_root = tmp_path / "prior_paired"
    monkeypatch.setattr(fit.pool.old, "ROOT", deep_root)
    source = {"backbone": "same"}
    paired = {"backbone": "older_top"}

    mask = raw["train"]
    records = {}
    for key in fit.pool.REUSED:
        _, records[key] = fit.pca.basis(
            (deep_root if key == "pair24" else prior) / "pca" / f"{key}.npz",
            x[key],
            mask,
            (paired if key == "pair24" else source) | {"view": key},
            True,
            3,
        )
    sealed = source | {"projection": records}
    monkeypatch.setattr(fit.baseline, "signature", lambda: source)
    monkeypatch.setattr(fit.deep, "signature", lambda: paired)
    monkeypatch.setattr(
        fit,
        "committed",
        lambda f: {
            "metadata": (paired | {"projection": {"pair24": records["pair24"]}})
            if f == fit.pool.old.FIT
            else sealed
        },
    )
    monkeypatch.setattr(fit.pool, "development", lambda: dict(x))
    a, _, receipts = fit.project(mask, {"job": 1}, True, 3)
    assert len(a) == 2 and all(receipts[k] == records[k] for k in fit.pool.REUSED)
    assert not (fit.pool.ROOT / "pca" / "wf8.npz").exists()
    assert not (fit.pool.ROOT / "pca" / "pair24.npz").exists()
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


def test_late_control_is_read_only_and_fully_replayed(monkeypatch):
    raw, proj = setup_panel()
    cfg = fit.CFG | {"rank": 4}
    state = {"projection": {"old": 11}}
    models = [[{"score": float(i + 1), "seed": s} for s in fit.SEEDS] for i in range(2)]
    target = {"selected": 0, "cases": models}

    def frozen(path):
        assert path == fit.pool.prior.FIT
        return {"metadata": state, "models": {"late": target}}

    calls = []

    def replay(arm, index, seed, stamp, config):
        assert arm == "late" and stamp == state and config == cfg
        calls.append((index, seed))
        return None, models[index][fit.SEEDS.index(seed)]

    monkeypatch.setattr(fit, "committed", frozen)
    monkeypatch.setattr(fit.baseline, "load", replay)
    monkeypatch.setattr(fit.prior, "audit", lambda *args: None)
    result = fit.calibrate("late", proj, raw, {}, True, cfg)
    assert result == target and calls == [(i, s) for i in range(2) for s in fit.SEEDS]
    target["selected"] = 1
    with pytest.raises(ValueError):
        fit.calibrate("late", proj, raw, {}, False, cfg)


@pytest.mark.parametrize("error", ["one_value", "axis", "dtype", "count"])
def test_compare_legacy_predictions_including_all_history_and_seed_axes(error):
    a = np.arange(3 * 4 * 2 * 11 * 8, dtype=np.float32).reshape(3, 4, 2, 11, 8)
    fit.verify_late(a, a.copy())
    b = a.copy()
    if error == "one_value":
        b[2, 3, 1, 10, 4] += 0.2
    if error == "axis":
        b = b[::-1]
    if error == "dtype":
        b = b.astype(np.float64)
    if error == "count":
        b = b[:2]
    with pytest.raises(ValueError):
        fit.verify_late(a, b)
