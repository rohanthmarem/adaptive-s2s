import numpy as np
import pytest
import torch

from adaptive_s2s import residual_projection as rp
from adaptive_s2s import speaker_views as sv
from adaptive_s2s.listener_reference import reference


def inputs():
    rng = np.random.default_rng(903)
    train = np.arange(29) % 4 != 0
    raw = rng.normal(size=(29, 13)).astype(np.float32)
    raw[0] = 80
    return raw, train, sv.fit_projection(raw, train, 5)


def test_complement_reconstructs_centered_rows_and_is_orthogonal():
    x, _, base = inputs()
    standardized = sv.standardized(x, base.mean, base.std) - base.center
    keep = rp.subspace(standardized, base.axes, "retained")
    drop = rp.subspace(standardized, base.axes, "discarded")
    np.testing.assert_allclose(keep + drop, standardized, atol=1e-13)
    np.testing.assert_allclose(drop @ base.axes, 0, atol=1e-13)
    np.testing.assert_allclose(keep @ drop.T, 0, atol=1e-13)
    np.testing.assert_array_equal(
        rp.subspace(standardized, base.axes, "full"), standardized
    )
    with pytest.raises(ValueError):
        rp.subspace(standardized, base.axes, "wrong")


@pytest.mark.parametrize("kind", ["full", "retained", "discarded"])
def test_training_scale_never_reads_validation(kind):
    x, train, base = inputs()
    scale = rp.train_scale(base, x, train, kind, 1e-4)
    features = rp.features(base, x, kind, scale)
    changed = x.copy()
    changed[~train] *= -20
    assert rp.train_scale(base, changed, train, kind, 1e-4) == scale
    assert features.dtype == np.float32
    assert np.mean(features[train].astype(float) ** 2) == pytest.approx(1)
    with pytest.raises(ValueError):
        rp.train_scale(base, x, ~np.ones_like(train), kind, 1e-4)
    with pytest.raises(ValueError):
        rp.features(base, x, kind, 0)
    changed[0, 0] = np.nan
    with pytest.raises(ValueError):
        rp.features(base, changed, kind, scale)


def test_initial_state_preserves_head_rng_and_activations():
    torch.manual_seed(191)
    start = torch.get_rng_state().clone()
    adapter = rp.Update(3, 13, 5, 2, 2, 307)
    assert torch.equal(start, torch.get_rng_state())
    assert sum(t.numel() for t in adapter.parameters()) == 108
    x = torch.randn((21, 25))
    extra = torch.randn((21, 3, 13))
    assert torch.equal(adapter(x, extra), x)
    adapter(x, extra).square().sum().backward()
    assert torch.count_nonzero(adapter.left.grad) == 0
    assert torch.count_nonzero(adapter.right.grad) == 30
    assert not torch.equal(adapter.left[0], adapter.left[1])
    assert torch.equal(adapter.left, rp.Update(3, 13, 5, 2, 2, 307).left)


@pytest.mark.parametrize("kind", ["discarded", "retained", "full"])
@pytest.mark.parametrize("power", [0.0, 0.25])
def test_folding_preserves_whitening_query_and_causal_history(kind, power):
    x, train, basis = inputs()
    scale = rp.train_scale(basis, x, train, kind, 1e-4)
    extra = torch.from_numpy(rp.features(basis, x, kind, scale))
    frozen = torch.from_numpy(sv.project(basis, x, power))
    u = rp.Update(1, 13, 5, 3, 2, 72)
    with torch.no_grad():
        u.right.copy_(torch.arange(15).reshape(1, 3, 5) / 53)
    context = torch.ones((29, 7))
    packed = torch.cat((context, frozen), 1)
    output = u(packed, extra[:, None, :]).detach().numpy()
    np.testing.assert_array_equal(output[:, :7], context)
    merged = u.merge(0, basis, kind, power, scale)
    explicit = output[:, 7:]
    folded = sv.project(merged, x, power)
    np.testing.assert_allclose(folded, explicit, atol=3e-6)
    np.testing.assert_array_equal(merged.variance, basis.variance)
    assert not np.shares_memory(merged.axes, basis.axes)
    hist = np.full((len(x), 2), -1)
    hist[1:, 0] = np.arange(len(x) - 1)
    hist[2:, 1] = np.arange(len(x) - 2)
    prior = torch.from_numpy(reference(packed.numpy(), hist))
    latent = torch.from_numpy(reference(extra.numpy(), hist))
    before = u(prior, latent[:, None, :]).detach().numpy()
    np.testing.assert_allclose(before, reference(output, hist), atol=2e-6)
    x[10:] = -23
    np.testing.assert_array_equal(sv.project(merged, x, power)[:10], folded[:10])


def test_no_silent_update_shape_or_nonfinite_merge():
    _, _, basis = inputs()
    u = rp.Update(1, 13, 5, 3, 2, 72)
    with pytest.raises(ValueError):
        u(torch.zeros(4, 7), torch.zeros(4, 2, 13))
    with torch.no_grad():
        u.left[0, 2, 0] = torch.nan
    with pytest.raises(ValueError):
        u.merge(0, basis, "full", 0.25, 1)
