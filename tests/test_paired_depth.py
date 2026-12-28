import numpy as np
import pytest
import torch
from torch.nn import functional as F

from adaptive_s2s.paired_depth import arrange, deepen, ranking
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect


def model():
    torch.manual_seed(682)
    return StreamingAffect(EncoderConfig(width=32, heads=2, layers=3, pool_width=40, dropout=0.12))


def test_deep_model_is_an_independent_exact_causal_copy():
    parent = model().eval()
    x = torch.randn(4, 28, 42)
    mask = torch.arange(7)[None, :] < torch.tensor([4, 6, 7, 1])[:, None]
    original = parent(x, mask)
    deep = deepen(parent)
    assert deep.cfg.layers == 6 and len(parent.layers) == 3
    assert not deep.training
    for new, old in zip(deep(x, mask), original, strict=True):
        torch.testing.assert_close(new, old, atol=1e-6, rtol=0)
    cache = None
    pieces = []
    for block in torch.split(x, [4, 12, 8, 4], dim=1):
        output, cache = deep.encode(block, cache)
        pieces.append(output)
    assert len(cache) == 6
    torch.testing.assert_close(torch.cat(pieces, 1), parent.encode(x)[0], atol=2e-6, rtol=1e-5)
    deep.train()
    optimizer = torch.optim.SGD(deep.parameters(), lr=0.02)
    deep(x, mask)[1].square().mean().backward()
    for layer in deep.layers[1::2]:
        for part in (layer.local, layer.project, layer.ff[-1]):
            assert torch.isfinite(part.weight.grad).all() and part.weight.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.allclose(deep.eval()(x, mask)[1], original[1])
    for a, b in zip(parent(x, mask), original, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    restored = StreamingAffect(deep.cfg).eval()
    restored.load_state_dict(deep.state_dict())
    assert torch.equal(restored(x, mask)[1], deep(x, mask)[1])


def test_pair_objective_is_the_vote_expectation_and_has_no_class_prior_gradient():
    scores = torch.tensor(
        [[0.2, 1.0, 0.7, -0.5, 1.0, 2.0, 0.0, 1.0], [1.0, 0.1, 1.5, 1.0, -5.0, 2.0, 1.0, 0.8]],
        dtype=torch.float64,
        requires_grad=True,
    )
    votes = torch.tensor(
        [[0.6, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.1, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0]],
        dtype=scores.dtype,
    )
    widths = torch.tensor([6, 6])
    value = ranking(scores, votes, widths)
    expected = sum(
        votes[0, i]
        * votes[1, j]
        * F.softplus(scores[1, i] + scores[0, j] - scores[0, i] - scores[1, j])
        for i in range(8)
        for j in range(8)
    )
    torch.testing.assert_close(value, expected[None])
    torch.testing.assert_close(value, ranking(scores.flip(0), votes.flip(0), widths))
    torch.testing.assert_close(value, ranking(scores + torch.arange(8) * 2, votes, widths))
    value.sum().backward()
    assert torch.equal(scores.grad[0], -scores.grad[1])
    assert not scores.grad[:, 3:].any()
    assert torch.isfinite(ranking(scores * 1.0e6, votes, widths)).all()


def test_calm_is_identifiable_in_ravdess_only_in_the_joint_task():
    scores = torch.zeros(4, 8, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        scores[0::2, 6] = 5.0
        scores[1::2, 4] = 5.0
    votes = F.one_hot(torch.tensor([4, 0, 4, 0]), 8).double()
    loss = ranking(scores, votes, torch.tensor([7, 7, 8, 8]))
    torch.testing.assert_close(loss[0], F.softplus(scores[0, 0]))
    torch.testing.assert_close(loss[1], F.softplus(scores[1, 4]))
    loss.sum().backward()
    assert scores.grad[0, 6] < 0 and scores.grad[2, 6] == 0


def test_joint_loss_helps_the_same_sentence_when_a_matching_cue_changes():
    s = torch.eye(8)[[2, 3, 1, 0]]
    code = torch.tensor([8] * 4)
    truth = ranking(6 * s, s, code)
    swapped = ranking(6 * s.flip(0), s, code)
    assert (truth < swapped).all()
    assert (truth > 0).all()


@pytest.mark.parametrize("bad", ["odd", "target", "width"])
def test_rank_rejects_incomplete_or_misshaped_input(bad):
    scores = torch.zeros(3 if bad == "odd" else 2, 8)
    votes = torch.ones_like(scores) / 8
    with pytest.raises(ValueError):
        ranking(
            scores,
            votes[:1] if bad == "target" else votes,
            torch.tensor([7] if bad == "width" else [7] * len(scores)),
        )


def layout():
    codes = np.array([6] * 8 + [7] * 7 + [8] * 5 + [8, 7])
    groups = np.array([91, 91, 91, 91, 0, 0, 0, 2, 1, 1, 1, 1, 4, 4, 5, 8, 8, 9, 9, 10, -1, -1])
    return groups, codes, np.arange(20)


def test_batch_order_covers_every_training_example_once_and_only_scores_real_pairs():
    groups, codes, train = layout()
    order, weight = arrange(groups, codes, train, 41, 2)
    assert sorted(order.tolist()) == list(range(20))
    assert weight.shape == (10,) and (weight >= 0).all()
    assert weight.sum() == pytest.approx(10)
    left = order[::2]
    right = order[1::2]
    assert np.array_equal(groups[left] == groups[right], weight > 0)
    assert (weight > 0).sum() == 8
    for k in (6, 7, 8):
        assert weight[codes[left] == k].sum() == pytest.approx(10 / 3)
    again = arrange(groups, codes, train, 41, 2)
    assert np.array_equal(order, again[0]) and np.array_equal(weight, again[1])
    assert not np.array_equal(order, arrange(groups, codes, train, 41, 3)[0])


@pytest.mark.parametrize("bad", ["odd", "dev", "empty", "cross", "duplicate", "unused", "dtype"])
def test_schedule_enforces_training_boundaries(bad):
    g, c, t = layout()
    if bad == "odd":
        t = t[:-1]
    if bad == "dev":
        g[0] = -1
    if bad == "empty":
        g[:8] = np.arange(30, 38)
    if bad == "cross":
        g[0] = 4
    if bad == "duplicate":
        t[1] = 0
    if bad == "unused":
        g[-1] = 91
    if bad == "dtype":
        g = g.astype(float)
    with pytest.raises(ValueError):
        arrange(g, c, t, 41, 1)
