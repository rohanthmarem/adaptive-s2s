from itertools import product

import numpy as np
import pytest
import torch

from scripts.v6_packet_fit import Router, distribution, expected, window_cost


def test_stopping_law_cannot_see_later_logits():
    logits = torch.zeros(4, 3, requires_grad=True)
    probs = distribution(logits)
    torch.testing.assert_close(probs, torch.tensor([[0.5, 0.25, 0.125, 0.125]]).expand(4, -1))
    torch.testing.assert_close(probs.sum(-1), torch.ones(4))
    probs[:, :2].sum().backward()
    assert logits.grad[:, :2].abs().sum() > 0
    assert logits.grad[:, 2].count_nonzero() == 0


def test_each_pair_cost_is_within_packet_distortion():
    x = torch.randn(29, 6, generator=torch.Generator().manual_seed(3))
    loss = window_cost(x)
    assert loss.shape == (5, 4, 4)
    for n, left, right in product(range(5), range(4), range(4)):
        segment = x[4 * n + 2 + left : 4 * n + 6 + right]
        residual = (segment - segment.mean(0)).square().mean(-1).sum() / 4
        torch.testing.assert_close(loss[n, left, right], residual, atol=0.00001, rtol=0.00001)

def test_expected_cost_equals_exhaustive_route_probability_and_both_endpoints_learn():
    left = torch.tensor([[-1.0, 1.1, -0.5]], requires_grad=True)
    right = torch.tensor([[0.1, 0.9, -0.8]], requires_grad=True)
    cost = torch.arange(16).reshape(1, 4, 4).float()
    value = expected(left, right, cost)
    reference = sum(
        distribution(left)[0, i] * distribution(right)[0, j] * cost[0, i, j]
        for i, j in product(range(4), repeat=2)
    )
    torch.testing.assert_close(value, reference)
    value.backward()
    assert left.grad.norm() > 0 and right.grad.norm() > 0

def test_router_starts_from_equal_projections_and_commits_at_current_tick():
    torch.manual_seed(11)
    model = Router(12)
    torch.testing.assert_close(model.key.weight, model.query.weight)
    x = torch.randn(28, 12)
    full = model.decisions(x)
    for limit in range(1, len(x) + 1):
        np.testing.assert_array_equal(model.decisions(x[:limit]), full[:limit])
    assert full.dtype == bool and not full[:2].any()


def test_true_loss_propagates_gradients_to_both_projectors():
    torch.manual_seed(33)
    x = torch.randn(102, 12)
    model = Router(12)
    optim = torch.optim.AdamW(model.parameters(), lr=0.01)
    target = window_cost(x)
    hist = []
    for _ in range(8):
        optim.zero_grad()
        logits = model(x[1:-1].reshape(-1, 4, 12))
        loss = expected(logits[:-1], logits[1:], target)
        hist.append(loss.item())
        loss.backward()
        for parameter in (model.key.weight, model.query.weight, model.bias):
            assert torch.isfinite(parameter.grad).all() and parameter.grad.norm() > 0
        optim.step()
    assert hist[-1] < hist[0]


def test_short_tails_are_preserved_but_excluded_from_optimization():
    with pytest.raises(ValueError):
        window_cost(torch.randn(9, 12))
    a = torch.randn(13, 10)
    torch.testing.assert_close(window_cost(a[:10]), window_cost(a))
    assert Router(10).decisions(a).shape == (13,)
