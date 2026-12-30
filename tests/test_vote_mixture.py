import pytest
import torch
from torch.nn import functional as F

from adaptive_s2s import vote_mixture as vm
from adaptive_s2s.deep_consensus import SevenViews


def votes():
    return torch.tensor(
        [
            [0.2, 0.6, 0.2, 0, 0, 0, 0, 0],
            [0, 0, 0.5, 0.5, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 1.0, 0],
            [0.125] * 8,
        ]
    )


@pytest.mark.parametrize("split", [True, False])
def test_no_listener_is_lost_when_modes_tie(split):
    y = votes()
    first, second, m = vm.decompose(y, split)
    torch.testing.assert_close(first + second, y)
    torch.testing.assert_close(m, y.amax(-1))
    torch.testing.assert_close(first.sum(-1), m)
    assert first.min() >= 0 and second.min() >= 0
    assert torch.equal(first[2], y[2])
    assert torch.all(second[2] == 0)
    if split:
        assert torch.equal(first[0], torch.tensor([0.0, 0.6, 0, 0, 0, 0, 0, 0]))
        torch.testing.assert_close(first[1], 0.5 * y[1])
        torch.testing.assert_close(first[3], y[3] / 8)
    else:
        torch.testing.assert_close(first, y * m.unsqueeze(1))


@pytest.mark.parametrize(
    "invalid",
    [
        torch.ones(1, 8),
        torch.ones(1, 7) / 7,
        torch.full((1, 8), float("nan")),
        torch.tensor([[-1.0, 2, 0, 0, 0, 0, 0, 0]]),
        torch.empty((0, 8)),
    ],
)
def test_invalid_listener_distributions_are_rejected(invalid):
    with pytest.raises(ValueError):
        vm.decompose(invalid, True)


def test_log_space_mixture_has_the_requested_probability_mass():
    a = torch.randn(4, 8, dtype=torch.double)
    b = torch.randn_like(a)
    g = torch.tensor([-10000.0, 0.0, 1.0, 10000.0], dtype=torch.double)
    x = vm.combine(a, b, g)
    assert x.shape == a.shape and torch.isfinite(x).all()
    p = torch.sigmoid(g)[:, None]
    torch.testing.assert_close(x.exp(), p * a.softmax(-1) + (1 - p) * b.softmax(-1))
    torch.testing.assert_close(x, vm.combine(b, a, -g))
    torch.testing.assert_close(x, vm.combine(a + 33, b - 79, g))
    with pytest.raises(ValueError):
        vm.combine(a, b, g[:, None])


def test_mixture_preserves_seeded_base_and_adds_one_linear_readout():
    cfg = (4, 7, 11, 0.2, 0.1)
    torch.manual_seed(901)
    baseline = SevenViews(*cfg).eval()
    torch.manual_seed(901)
    model = vm.VoteMixture(*cfg).eval()
    x, h = torch.randn(10, 28), torch.randn(10, 28)
    with torch.inference_mode():
        prior, heads, hidden = baseline.training_output(x, h)
        out = model.branches(x, h)
        joint, individual = model(x, h)
        torch.testing.assert_close(out.first, prior, rtol=0, atol=0)
        torch.testing.assert_close(individual, heads, rtol=0, atol=0)
        torch.testing.assert_close(
            joint, vm.combine(prior, out.second, out.mix), rtol=0, atol=0
        )
        torch.testing.assert_close(
            torch.cat([out.second, out.mix[:, None]], 1), model.alternative(hidden)
        )
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(model) - count(baseline) == 12 * 9


def test_training_gradient_reaches_both_branches_and_mixing_score():
    torch.manual_seed(207)
    model = vm.VoteMixture(4, 7, 11, 0.2, 0.1)
    out = model.branches(torch.randn(4, 28), torch.zeros(4, 28))
    targets = votes()
    codes = torch.tensor([6, 7, 8, 8])
    loss = vm.auxiliary(out, targets, codes, split=True)
    assert loss.shape == (4,) and torch.isfinite(loss).all()
    expected = F.binary_cross_entropy_with_logits(
        out.mix, targets.amax(-1), reduction="none"
    )
    torch.testing.assert_close(loss[2], expected[2] - out.first.log_softmax(-1)[2, 6])
    loss.mean().backward()
    assert model.alternative.weight.grad.abs().sum(1).min() > 0
    assert model.base.fusion[1].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        vm.auxiliary(out, targets, torch.tensor([6, 7, 6, 8]), split=True)
