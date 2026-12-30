import math

import pytest
import torch
from torch.nn import functional as F

from adaptive_s2s import perceived_voice as voice


def distribution():
    target = torch.tensor(
        [
            [0.55, 0.10, 0, 0.05, 0, 0.30, 0, 0],
            [0.10, 0.60, 0.10, 0.10, 0.10, 0, 0, 0],
            [0, 0, 0, 0, 0.40, 0, 0.30, 0.30],
            [0.45, 0.25, 0.30, 0, 0, 0, 0, 0],
        ]
    )
    return target, torch.tensor([6, 6, 8, 8])


def test_conditional_likelihood_integrates_over_every_vote():
    torch.manual_seed(244)
    target, widths = distribution()
    scores = torch.randn(4, 8)
    scores[:2, 6:] = 65.0
    scores.requires_grad_()
    clips, pairs = voice.losses(scores, target, widths, True)
    expected_clip = expected_pair = 0.0
    ps = [
        row[:n].double().softmax(0).tolist()
        for row, n in zip(scores.detach(), widths, strict=True)
    ]
    for i, p in enumerate(ps):
        for c, q in enumerate(p):
            mass = float(target[i, c]) / len(ps)
            expected_clip -= mass * math.log(q)
            expected_pair -= mass * math.log(q / (q + ps[i ^ 1][c]))
    assert clips.item() == pytest.approx(expected_clip)
    assert pairs.item() == pytest.approx(expected_pair)
    (clips + pairs).backward()
    assert torch.isfinite(scores.grad).all()
    assert scores.grad[:2, 6:].count_nonzero() == 0
    assert (scores.grad[2:, 6:] != 0).all()


def test_no_pair_signal_if_predictions_equal_and_no_singleton_contrast():
    target, widths = distribution()
    x = torch.zeros_like(target)
    ce, pair = voice.losses(x, target, widths, True)
    assert pair.item() == pytest.approx(math.log(2))
    assert ce.item() == pytest.approx((math.log(6) + math.log(8)) / 2)
    ids = [0, 2]
    one, two = voice.losses(x[ids], target[ids], widths[ids], False)
    assert torch.equal(one, two)
    assert torch.allclose(ce, one)


def test_reverse_both_takes_preserves_loss_and_reversing_one_hurts():
    target, widths = distribution()
    scores = target.clamp_min(1e-5).log()
    a, b = voice.losses(scores, target, widths, True)
    for ids in [[1, 0, 3, 2], [2, 3, 0, 1]]:
        x, y = voice.losses(scores[ids], target[ids], widths[ids], True)
        assert torch.allclose(a, x)
        assert torch.allclose(b, y)
    _, swapped = voice.losses(scores[[1, 0, 3, 2]], target, widths, True)
    assert swapped > b


@pytest.mark.parametrize(
    "bad",
    ["rows", "count", "mixed", "mass", "nan", "outside", "negative", "width", "empty"],
)
def test_bad_likelihood_inputs_are_rejected(bad):
    y, n = distribution()
    x = torch.randn_like(y)
    if bad == "rows":
        x = x[:-1]
    if bad == "count":
        x, y, n = x[:-1], y[:-1], n[:-1]
    if bad == "mixed":
        n[0] = 8
    if bad == "mass":
        y[1].zero_()
    if bad == "nan":
        x[2, 6] = torch.nan
    if bad == "outside":
        y[0, 0], y[0, 7] = 0.05, 0.5
    if bad == "negative":
        y[1, 0], y[1, 1] = -0.1, 0.8
    if bad == "width":
        n[:2] = 7
    if bad == "empty":
        x, y, n = x[:0], y[:0], n[:0]
    with pytest.raises(ValueError):
        voice.losses(x, y, n, True)


def test_train_heads_use_visible_frames_and_ignore_frame_norm():
    torch.manual_seed(101)
    heads = voice.Readout(16)
    states = [torch.randn(4, 12, 16, requires_grad=True) for _ in range(2)]
    n = torch.tensor([4, 12, 8, 8])
    y, widths = distribution()
    out = heads(states, n)
    assert out.shape == (2, 4, 8)
    scaled = [s.detach() * (0.1 + torch.rand(4, 12, 1) * 30) for s in states]
    scaled[0][0, 4:] = 5.0
    torch.testing.assert_close(out, heads(scaled, n), rtol=1e-5, atol=2e-6)
    loss = voice.objective(out, y, widths, True, 0.35)
    exact = (
        sum(
            0.65 * ce + 0.35 * pair
            for ce, pair in (voice.losses(s, y, widths, True) for s in out)
        )
        / 2
    )
    torch.testing.assert_close(loss, exact)
    loss.backward()
    for s in states:
        assert s.grad[0, 4:].count_nonzero() == 0
        assert torch.isfinite(s.grad).all() and s.grad[0, :4].count_nonzero() > 0
    assert all(
        p.grad is not None and p.grad.count_nonzero() > 0 for p in heads.parameters()
    )


def test_pair_score_has_stationary_point_at_soft_votes():
    torch.manual_seed(110)
    scores = torch.randn(6, 8, requires_grad=True)
    votes = F.softmax(scores.detach(), -1)
    widths = torch.full((6,), 8)
    _, pair = voice.losses(scores, votes, widths, True)
    pair.backward()
    assert scores.grad.abs().max() < 2e-7
