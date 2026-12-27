import numpy as np
import pytest

from scripts import v6_transfer_fit as fit


def example():
    rng = np.random.default_rng(32)
    x = rng.normal(size=(32, 7)) * 40 - 130
    x[:, 0] = 1.0
    y = np.zeros((32, 8))
    y[np.arange(32), np.arange(32) % 8] = 1
    corpora = np.array(["cremad"] * 22 + ["ravdess"] * 10)
    return x, y, corpora


def test_adding_reference_rows_changes_neither_standardization_nor_logits():
    x, y, c = example()
    train = np.arange(32) < 28
    first, proof = fit.solve(x[train], y[train], c[train], 0.1)
    assert proof["iterations"] > 0
    x[~train] += 1e3
    second, _ = fit.solve(x[train], y[train], c[train], 0.1)
    np.testing.assert_array_equal(fit.apply(first, x), fit.apply(second, x))
    assert np.max(abs(first[0][:, 0])) < 1e-8
    assert fit.apply(first, x).shape == y.shape


def test_encoder_affine_is_exact_and_balanced_objective_is_replication_invariant():
    import torch

    x, y, c = example()
    selected, stats = fit.solve(x, y, c, 0.01)
    assert stats["gradient"] < 1e-4
    linear = fit.head(selected)
    np.testing.assert_allclose(
        linear(torch.tensor(x, dtype=torch.float32)).detach().numpy(),
        fit.apply(selected, x),
        rtol=1e-5,
        atol=1e-5,
    )
    rows = np.r_[np.arange(len(c)), np.where(c == "cremad")[0]]
    repeated, _ = fit.solve(x[rows], y[rows], c[rows], 0.01)
    np.testing.assert_allclose(
        fit.apply(repeated, x), fit.apply(selected, x), atol=1e-4
    )


def test_out_of_range_labels_or_missing_corpora_cannot_silently_reduce_the_fit():
    x, y, c = example()
    for ys, names in [(y[:-2], c), (y * 2, c), (y, c[:3]), (y, c.tolist()[:1] * 32)]:
        with pytest.raises(ValueError):
            fit.solve(x, ys, np.asarray(names), 0.1)


def test_acoustic_selection_uses_validation_votes_only():
    _x, y, c = example()
    z = y + np.linspace(-1, 1, 8)
    p = fit.risk(z, y, c)
    assert fit.risk(2 * y, y, c) < p < fit.risk(-z, y, c)


def test_ill_conditioned_fit_respects_budget_and_original_penalty():
    rng = np.random.default_rng(143)
    n = 600
    x = (
        rng.normal(size=(n, 2)) @ rng.normal(size=(2, 512))
        + rng.normal(size=(n, 512)) * 0.02
    )
    y = np.eye(8)[rng.integers(8, size=n)]
    c = np.array(["cremad"] * 400 + ["ravdess"] * 200)
    (w, b), stats = fit.solve(x, y, c, 0.001)
    assert stats["converged"] and stats["iterations"] <= 400
    weight = fit.weights(c)
    mean = weight @ x
    scale = np.maximum(np.sqrt(weight @ ((x - mean) ** 2)), 0.01)
    z = x @ w.T + b
    prob = np.exp(fit.log_softmax(z, axis=1))
    d = (prob - y) * weight[:, None]
    grad = ((x - mean) / scale).T @ d + 0.001 * (w * scale).T
    assert np.abs(grad).max() < 1.0e-4
    assert np.abs(d.sum(0)).max() < 1.0e-4
    true_loss = fit.risk(z, y, c) + 0.0005 * np.square(w * scale).sum()
    assert stats["loss"] == pytest.approx(true_loss, abs=1e-9)
