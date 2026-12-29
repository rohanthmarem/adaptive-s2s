import numpy as np
import pytest

from scripts import v6_synthetic_voice_fit as fit


def inputs(n=10):
    return {k: np.full((n, 192), i, dtype=np.float32) for i, k in enumerate(sorted(fit.VIEWS))}


def sample(n=10):
    values = np.eye(5, dtype=np.float64)[np.arange(n) % 5]
    return {k: values.copy() for k in fit.MODELS}


@pytest.mark.parametrize(
    "name",
    [
        "gated",
        "raw",
        "anchor",
        "wide",
        "late",
        "compact",
        "speech",
        "raw_speech",
        "shallow",
        "reassigned",
    ],
)
def test_stack_order_and_width_follow_protocol(name):
    features = inputs()
    x = fit.stack(features, name)
    keys = fit.MODELS[name]
    assert x.shape == (10, len(keys) * 192)
    assert x.dtype == np.float32
    for j, field in enumerate(keys):
        np.testing.assert_array_equal(x[:, j * 192 : j * 192 + 192], features[field])


@pytest.mark.parametrize(
    "case", ["missing", "length", "rank", "vector", "dtype", "empty", "nan", "model"]
)
def test_fitting_rejects_incomplete_or_changed_features(case):
    values = inputs()
    if case == "missing":
        values.pop("wf4")
    if case == "length":
        values["wf4"] = values["wf4"][:-1]
    if case == "rank":
        values["wf4"] = values["wf4"][:, :191]
    if case == "vector":
        values["wf4"] = values["wf4"][:, 0]
    if case == "dtype":
        values["wf4"] = values["wf4"].astype(np.float64)
    if case == "empty":
        values = inputs(0)
    if case == "nan":
        values["wf4"][3, 2] = np.nan
    with pytest.raises(ValueError):
        fit.stack(values, "history" if case == "model" else "gated")


def test_same_recording_same_prediction_no_consulting_its_neighbor():
    z = sample()
    origin = z["gated"].copy()
    expanded = fit.controls(z, 10)
    assert set(expanded) == set(z) | {"exchanged", "uniform"}
    np.testing.assert_array_equal(expanded["exchanged"], origin[np.arange(10) ^ 1])
    np.testing.assert_array_equal(expanded["uniform"], np.full_like(origin, 1 / 5))
    np.testing.assert_array_equal(z["gated"], origin)
    assert not np.shares_memory(expanded["gated"], expanded["exchanged"])
    z["gated"][1] = origin[4]
    changed = fit.controls(z, 10)
    np.testing.assert_array_equal(changed["gated"][::2], origin[::2])


@pytest.mark.parametrize(
    "case",
    [
        "extra",
        "missing",
        "negative",
        "zero",
        "sum",
        "nan",
        "width",
        "odd",
        "rows",
        "short",
        "shape",
    ],
)
def test_control_construction_requires_all_raw_posteriors(case):
    z = sample()
    if case == "extra":
        z["foo"] = z["compact"]
    if case == "missing":
        z.pop("wide")
    if case == "negative":
        z["speech"][0, :2] = [1.1, -0.1]
    if case == "zero":
        z["raw"][:] = 0
    if case == "sum":
        z["anchor"][0, 1] = 2e-4
    if case == "nan":
        z["compact"][0, 1] = np.nan
    if case == "width":
        z["wide"] = z["wide"][:, :4]
    if case == "short":
        z["compact"] = z["compact"][:-2]
    if case == "shape":
        z["compact"] = z["compact"].reshape(2, 5, 5)
    n = {"odd": 9, "rows": 8}.get(case, 10)
    with pytest.raises(ValueError):
        fit.controls(z, n)


def test_reassigned_matches_distribution_and_has_unchanged_acoustics():
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0, 0, 3, 0, 3, 2, 4, 2, 4])
    x = inputs(len(y))
    order = y.copy()
    altered, audit = fit.prior.reassign(y)
    np.testing.assert_array_equal(y, order)
    assert np.count_nonzero(altered != y) == len(y) // 2
    np.testing.assert_array_equal(np.sort(altered), np.sort(y))
    np.testing.assert_array_equal(fit.stack(x, "gated"), fit.stack(x, "reassigned"))
    assert sum(b["swaps"] for b in audit.values()) == 4


def synthetic_train():
    gen = np.random.default_rng(8074)
    y = np.tile(np.arange(5), 6)
    x = gen.normal(0, 0.1, (len(y), 10)).astype(np.float32)
    x[np.arange(len(y)), y] += 1
    x[:, -1] = 42
    return x, y


def test_source_solver_freezes_standardizer_before_development():
    x, y = synthetic_train()
    val = x[:10].copy()
    val[:, -1] = 200
    model, r = fit.prior.select(x, y, val, y[:10])
    np.testing.assert_allclose(model["mean"], x.astype(np.float64).mean(0))
    np.testing.assert_allclose(model["scale"][-1], 1e-5)
    assert len(r["grid"]) == 20
    assert r["selected"] == fit.probe.best(r["grid"])
    assert np.all(fit.probe.probabilities(model, x).argmax(1) == y)
    np.testing.assert_array_equal(y, np.tile(np.arange(5), 6))


def test_shuffled_selection_uses_true_dev_labels_only(monkeypatch):
    y = np.tile(np.arange(5), 6)
    answers = y[:10].copy()
    captured = []

    def select(x, train, v, dev):
        captured.append([train.copy(), dev.copy()])
        return {}, {}

    monkeypatch.setattr(fit.prior, "select", select)
    x = inputs(len(y))
    d = inputs(len(answers))
    fit.estimate("reassigned", x, y, d, answers)
    fit.estimate("gated", x, y, d, answers)
    np.testing.assert_array_equal(captured[0][0], fit.prior.reassign(y)[0])
    np.testing.assert_array_equal(captured[1][0], y)
    for _, a in captured:
        np.testing.assert_array_equal(a, answers)


def test_protocol_validates_the_source_dimensions_and_solver():
    plan = fit.design()
    assert plan["models"]["gated"] == ["small", "wide_delta", "wf4", "wf8", "wf16"]
    assert plan["models"]["wide"] == ["small", "wide_delta", "early", "middle", "final"]
    assert fit.RANK == 192 and len(fit.MODELS) == 10 and fit.probe.K == 5


def test_storage_validation_rejects_dtype_shape_and_numeric_changes():
    expected = sample()
    fit.compare(expected, sample())
    for v in (expected["gated"].astype(np.float32), expected["gated"][::-1], expected["gated"][:5]):
        with pytest.raises(ValueError):
            fit.compare(expected, expected | {"gated": v})


def test_frozen_classifier_rejects_edited_selection_or_calibration(monkeypatch, tmp_path):
    x, y = synthetic_train()
    x = np.pad(x, ((0, 0), (0, 182)))
    trained, detail = fit.prior.select(x, y, x[:10], y[:10])
    sha = fit.data.feats.publish(tmp_path / "single.npz", trained)
    monkeypatch.setattr(fit, "path", lambda name: tmp_path / "single.npz")
    entry = detail | {"sha256": sha}
    fit.restore("compact", entry)
    for k, val in (
        ("dimension", 191),
        ("grid", detail["grid"][1:]),
        ("selected", -1),
        ("sha256", "f" * 64),
    ):
        with pytest.raises(ValueError):
            fit.restore("compact", entry | {k: val})
    with pytest.raises(ValueError):
        fit.restore("raw", entry)
