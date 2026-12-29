import pytest
import torch
from torch.nn import functional as F

from adaptive_s2s import conditional_labels as head


def logits(n=6):
    return torch.randn((n, 8), dtype=torch.float64, generator=torch.Generator().manual_seed(17))


def test_nested_has_example_level_gates():
    z = logits()
    got = head.log_prob(z, "nested").exp()
    calm = z[:, 6].sigmoid()
    surprise = z[:, 7].sigmoid()
    expected = F.softmax(z[:, :6], -1) * (1 - surprise[:, None])
    combined = expected[:, 4].clone()
    expected[:, 4] = combined * (1 - calm)
    torch.testing.assert_close(got[:, :6], expected)
    torch.testing.assert_close(got[:, 6], combined * calm)
    torch.testing.assert_close(got[:, 7], surprise)


@pytest.mark.parametrize("kind", ["nested", "flat_merged", "split", "gate"])
def test_probability_conserving_and_stable_for_all_contexts(kind):
    logits_ = logits(30).reshape(2, 3, 5, 8) * 1000
    p = head.log_prob(logits_, kind)
    assert torch.isfinite(p).all()
    assert p.dtype == logits_.dtype
    torch.testing.assert_close(p.exp().sum(-1), torch.ones_like(p[..., 0]))
    torch.testing.assert_close(p[1, 2], head.log_prob(logits_[1, 2], kind))


def test_split_retains_possible_surprise_in_joint_softmax():
    z = logits()
    got = head.log_prob(z, "split").exp()
    base = z[:, [0, 1, 2, 3, 4, 5, 7]].softmax(-1)
    torch.testing.assert_close(got[:, 7], base[:, 6])
    torch.testing.assert_close(got[:, 6], base[:, 4] * z[:, 6].sigmoid())
    torch.testing.assert_close(got[:, 4] + got[:, 6], base[:, 4])


def test_gate_retains_joint_softmax_over_neutral_and_calm():
    z = logits()
    got = head.log_prob(z, "gate").exp()
    torch.testing.assert_close(got[:, :7], z[:, :7].softmax(-1) * (1 - z[:, 7].sigmoid())[:, None])
    torch.testing.assert_close(got[:, 7], z[:, 7].sigmoid())
    torch.testing.assert_close(head.log_prob(z, "flat_merged"), z.log_softmax(-1))


def test_mass_is_merged_or_unobserved_exactly_once():
    x = torch.tensor([0.15, 0.1, 0.1, 0.1, 0.15, 0.1, 0.2, 0.1], dtype=torch.float64)
    z = x.log().expand(3, -1)
    code = torch.tensor([6, 7, 8])
    mapped = head.project(z, code).exp()
    torch.testing.assert_close(mapped.sum(-1), torch.ones(3, dtype=x.dtype))
    torch.testing.assert_close(mapped[0, 4], (x[4] + x[6]) / (1 - x[7]))
    torch.testing.assert_close(mapped[1, 4], x[4] + x[6])
    torch.testing.assert_close(mapped[2], x)
    assert mapped[0, 6] == 0 and mapped[0, 7] == 0 and mapped[1, 6] == 0


def test_hidden_split_receives_no_gradient_or_false_negative():
    z = logits(3).requires_grad_()
    targets = F.one_hot(torch.tensor([4, 4, 6]), 8).double()
    codes = torch.tensor([6, 7, 8])
    loss = head.loss(head.log_prob(z, "nested"), targets, codes)
    loss.sum().backward()
    torch.testing.assert_close(z.grad[:2, 6], torch.zeros(2, dtype=z.dtype), rtol=0, atol=1e-12)
    assert abs(z.grad[0, 7]) < 1e-12
    assert z.grad[1, 7] > 0 and z.grad[2, 6] < 0
    torch.testing.assert_close(loss[0], -z[0, :6].log_softmax(0)[4])


def test_auxiliary_uses_same_support_as_fused_head():
    z = logits()
    single = logits(30).reshape(6, 5, 8)
    t = F.one_hot(torch.tensor([0, 2, 4, 5, 6, 7]), 8).double()
    code = torch.tensor([6, 6, 7, 8, 8, 7])
    aux = torch.stack([head.loss(a, t, code) for a in single.unbind(1)])
    expected = head.loss(z, t, code) + 0.2 * aux.mean(0)
    torch.testing.assert_close(head.objective(z, single, t, code, 0.2), expected)
    with pytest.raises(ValueError):
        head.objective(z, single[:, :4], t, code, 0.2)


def test_hidden_vote_rejected():
    y = torch.eye(8, dtype=torch.float64)
    codes = torch.full((8,), 6)
    with pytest.raises(ValueError):
        head.loss(logits(8), y, codes)


def test_nonfinite_or_invalid_layout_rejected():
    for z in (logits()[:, :7], logits() * torch.nan, logits().long()):
        with pytest.raises(ValueError):
            head.log_prob(z, "nested")
    with pytest.raises(ValueError):
        head.log_prob(logits(), "unknown")
    with pytest.raises(ValueError):
        head.project(logits(), torch.zeros(6, dtype=torch.long))


def test_wrapper_can_restore_speaker_view_state_without_losing_gradients():
    model = head.ConditionalViews(4, 5, 6, 0, 0, mode="nested")
    x = torch.randn(7, 20)
    fused, views = model(x, x)
    assert fused.shape == (7, 8) and views.shape == (7, 5, 8)
    torch.testing.assert_close(fused.exp().sum(-1), torch.ones(7))
    (fused.square().mean() + views.square().mean()).backward()
    assert all(v.grad is not None and v.grad.isfinite().all() for v in model.parameters())
