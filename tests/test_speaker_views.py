import numpy as np
import pytest
import torch

from adaptive_s2s import speaker_views as sv


def test_pca_preserves_training_support_and_scales_without_evaluation():
    rng = np.random.default_rng(281)
    x = rng.normal(size=(100, 9)).astype(np.float32)
    x[:, 8] = 3
    x[:, 5] *= 5
    train = np.arange(100) % 5 > 0
    basis = sv.fit_projection(x, train, 4)
    changed = x.copy()
    changed[~train] = -500
    again = sv.fit_projection(changed, train, 4)
    np.testing.assert_array_equal(basis.axes, again.axes)
    assert np.all(np.diff(basis.variance) <= 0)
    assert np.all(basis.axes[np.abs(basis.axes).argmax(0), np.arange(4)] > 0)
    np.testing.assert_allclose(basis.axes.T @ basis.axes, np.eye(4), atol=1e-12)
    np.testing.assert_allclose(basis.mean, x[train].mean(0, dtype=np.float64), atol=1e-8)
    assert basis.std[8] == 1e-5
    for power in (0.0, 0.25):
        values = sv.project(basis, x, power)
        assert values.dtype == np.float32 and values.shape == (100, 4)
        np.testing.assert_allclose(np.mean(values[train] ** 2), 1, atol=1e-6)
        expected = basis.variance ** (1 - 2 * power)
        np.testing.assert_allclose(values[train].var(0), expected / expected.mean(), atol=1e-6)
        np.testing.assert_allclose(
            sv.project(basis, changed[~train], power),
            sv.project(again, changed, power)[~train],
            atol=2e-6,
        )
        np.testing.assert_allclose(
            sv.project(basis, changed[:1], power)[0],
            sv.project(basis, changed, power)[0],
            atol=2e-6,
        )


def test_invalid_projection_or_insufficient_support_fails():
    rng = np.random.default_rng(72)
    x = rng.normal(size=(21, 4)).astype(np.float32)
    mask = np.arange(21) < 16
    for y, m, rank in [
        (x, mask, 5),
        (x, mask, 0),
        (x, ~mask, 6),
        (x, mask.astype(int), 2),
        (x[:, 0], mask, 2),
        (x, mask[:2], 2),
        (np.ones_like(x), mask, 3),
        (x * np.nan, mask, 3),
    ]:
        with pytest.raises(ValueError):
            sv.fit_projection(y, m, rank)
    basis = sv.fit_projection(x, mask, 3)
    with pytest.raises(ValueError):
        sv.project(basis, x[:, :2], 0.25)
    with pytest.raises(ValueError):
        sv.project(basis, x, 0.8)
    with pytest.raises(ValueError):
        sv.project(basis._replace(variance=-basis.variance), x, 0.25)
    with pytest.raises(ValueError):
        sv.project(basis, x * np.nan, 0.25)


def test_five_equal_readouts_dependency_gradients_and_history():
    torch.manual_seed(709)
    net = sv.SpeakerViews(5, 12, 8, 0.0, 0.15)
    x = torch.randn(10, 25)
    h = torch.randn(10, 25)
    net.eval()
    z, heads = net(x, h)
    assert heads.shape == (10, 5, 8)
    assert z.shape == (10, 8)
    repeat, _ = net(x, h)
    assert torch.equal(z, repeat)
    assert not torch.equal(net(x, torch.zeros_like(h))[0], z)
    changed = x.clone()
    changed[:, 10:15] *= -1
    other, single = net(changed, h)
    for i in range(5):
        assert torch.equal(heads[:, i], single[:, i]) == (i != 2)
    assert not torch.equal(z, other)
    net.train()
    logits, auxiliary = net(x, h)
    (logits.square().mean() + auxiliary.square().mean()).backward()
    for parameter in net.parameters():
        assert torch.isfinite(parameter.grad).all() and torch.count_nonzero(parameter.grad)
    with pytest.raises(ValueError):
        net(x, h[:, :20])
    with pytest.raises(ValueError):
        net(x[:, :20], h[:, :20])


def test_whole_view_suppression_keeps_anchor_and_does_not_hide_auxiliary_losses():
    net = sv.SpeakerViews(5, 12, 8, 0.0, 1.0)
    x = torch.randn(13, 25)
    h = torch.randn_like(x)
    net.train()
    before, individual = net(x, h)
    x[:, 5:] += 1.0
    other, changed = net(x, h)
    assert torch.equal(before, other)
    assert not torch.equal(individual, changed)
    x[:, :5] *= -1
    assert not torch.equal(net(x, h)[0], other)
    net.eval()
    z, heads = net(x, h)
    assert not torch.equal(z, before)
    with torch.no_grad():
        for p in net.fusion.parameters():
            p.zero_()
    torch.testing.assert_close(net(x, h)[0], heads.mean(dim=1))
