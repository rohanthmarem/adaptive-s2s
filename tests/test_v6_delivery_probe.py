import numpy as np
import pytest

from scripts import v6_delivery_probe as est


def panel():
    rng = np.random.default_rng(32)
    rows = np.repeat(np.arange(5), 20)
    x = np.eye(5)[rows] + 0.17 * rng.standard_normal((len(rows), 5))
    x = np.column_stack([x, x[:, 0], np.ones(len(x))])
    return x, rows


def test_logistic_derivative_and_bias_regularization():
    x, y = panel()
    theta = np.random.default_rng(24).normal(size=(x.shape[1] + 1) * 5)
    value, grad = est.objective(theta, x, y, 0.3)
    basis = np.eye(len(theta)) * 1e-5
    other = est.objective(theta, x, y, 0)
    assert value - other[0] == pytest.approx(0.15 * np.dot(theta[:-5], theta[:-5]))
    assert np.array_equal(grad[-5:], other[1][-5:])
    approx = [
        (est.objective(theta + d, x, y, 0.3)[0] - est.objective(theta - d, x, y, 0.3)[0]) / 2e-5
        for d in basis
    ]
    np.testing.assert_allclose(grad, approx, atol=1e-8)


def test_dev_labels_only_select_a_temperature_and_penalty_no_test_records_needed():
    train, y = panel()
    dev = train + np.array([0, 0, 0.25, 0, 0, 0, 0])
    chosen, summary = est.select(train, y, dev, y)
    assert len(summary["grid"]) == 20
    assert est.best(summary["grid"]) == summary["selected"]
    first = est.probabilities(chosen, dev)
    assert first.shape == (len(y), 5)
    np.testing.assert_allclose(first.sum(1), 1.0)
    assert (first.argmax(1) == y).mean() > 0.94
    np.testing.assert_allclose(chosen["mean"], train.mean(0))
    assert chosen["scale"][-1] == 1e-5
    np.testing.assert_allclose(est.probabilities(chosen, dev[:1]), first[:1])
    grid = summary["grid"]
    assert est.best([{**v, "nll": 1.0} for v in grid[::-1]]) == 19
    np.testing.assert_allclose(
        -np.log(first[np.arange(len(y)), y]).mean(), grid[summary["selected"]]["nll"]
    )


def test_missing_labels_nonfinite_and_mismatched_dimensions_fail_closed():
    x, y = panel()
    for args in [
        (x, y[:-1], x, y),
        (x, y, x[:, :-1], y),
        (x, y, x, np.full_like(y, -1)),
        (x, y, x, y.astype(float)),
        (x, y[:] * 0, x, y),
        (x + np.nan, y, x, y),
    ]:
        with pytest.raises(ValueError):
            est.select(*args)
    p, _info = est.select(x, y, x, y)
    for broken in [
        p | {"scale": p["scale"] * 0},
        p | {"bias": p["bias"] + np.nan},
        p | {"temperature": np.asarray(0.0)},
    ]:
        with pytest.raises(ValueError):
            est.probabilities(broken, x)
    with pytest.raises(ValueError):
        est.targets("test", {})


def test_features_come_only_from_frozen_acoustic_logits_and_frame_duration():
    ticks = np.array([2, 1], dtype=np.int32)
    raw = {"frames": np.zeros((12, 42), np.float32), "ticks": ticks}
    result = est.features(est.MODELS[0], raw, None)
    assert result.shape == (2, 9) and result[:, 0].tolist() == [2.0, 1.0]
    with pytest.raises(ValueError):
        est.features(est.MODELS[0], raw | {"delivery": np.asarray([0, 2])}, None)
    with pytest.raises(ValueError):
        est.features("unknown", raw, None)
