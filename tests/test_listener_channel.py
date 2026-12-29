import numpy as np
import pytest
import torch

from adaptive_s2s import listener_channel as lc
from adaptive_s2s.speaker_views import SpeakerViews


def model(kind="channel"):
    torch.manual_seed(19)
    return lc.ListenerChannel(3, 4, 6, 0.0, 0.0, kind, 2.5)


def test_hidden_labels_are_integrated_not_argmaxed():
    q = torch.tensor(
        [[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], [-7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0]]
    )
    observed = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [2.0, 0.0, -6.0, 1.0, 0.0, -7.0, 8.0, 3.0]]
    )
    table = torch.arange(64, dtype=torch.float32).reshape(8, 8) % 9
    score = lc.marginal(q, observed, table)
    oracle = torch.stack(
        [
            sum(w * (row + y).softmax(0) for w, row in zip(x.softmax(0), table, strict=True))
            for x, y in zip(q, observed, strict=True)
        ]
    )
    torch.testing.assert_close(score.exp(), oracle)
    assert not torch.allclose(score.exp(), (observed + table[-1]).softmax(1))


def test_uniform_channel_ignores_the_actor():
    x = torch.randn(5, 8)
    y = torch.randn(5, 8)
    raw = lc.marginal(x, y, torch.zeros(8, 8))
    torch.testing.assert_close(raw, torch.log_softmax(y, 1))


def test_extreme_disagreement_has_finite_gradients():
    mean = torch.tensor([[9000.0, -9000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    a, b = mean.clone().requires_grad_(), (-mean).requires_grad_()
    transition = (torch.eye(8) * 17000).requires_grad_()
    z = lc.marginal(a, b, transition)
    assert torch.isfinite(z).all()
    (-z.mean()).backward()
    assert all(torch.isfinite(x.grad).all() for x in [a, b, transition])


def test_shifts_have_no_effect():
    x, y, m = torch.randn(4, 8), torch.randn(4, 8), torch.randn(8, 8)
    z = lc.marginal(x, y, m)
    torch.testing.assert_close(lc.marginal(x + 2, y - 9, m + torch.arange(8.0)[:, None]), z)


@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize("issue", ["width", "missing", "nonfinite", "type"])
def test_validate_logits(k, issue):
    a = [torch.ones(4, 8), torch.zeros(4, 8), torch.eye(8)]
    if issue == "width":
        a[k] = a[k][:, :-1]
    elif issue == "missing":
        a[k] = a[k][:-1]
    elif issue == "type":
        a[k] = a[k].long()
    else:
        a[k][-1, 0] = float("nan")
    with pytest.raises(ValueError):
        lc.marginal(*a)


def test_empty_examples_fail():
    x = torch.empty(0, 8)
    with pytest.raises(ValueError):
        lc.marginal(x, x, torch.eye(8))


@pytest.mark.parametrize("style", ["channel", "direct"])
def test_hidden_actor_has_no_input_label(style):
    m = model(style).eval()
    x, h = torch.randn(2, 11, 15)
    ll, v, i = m.components(x, h)
    z, s = m(x, h)
    assert z.shape == i.shape == (11, 8)
    assert s.shape == (11, 5, 8)
    assert torch.equal(z, ll) and torch.equal(v, s)
    assert isinstance(m, SpeakerViews)
    if style == "channel":
        torch.testing.assert_close(ll.logsumexp(1), torch.zeros(11))
    with pytest.raises(TypeError):
        m(x, h, torch.zeros(11))


def test_identical_baseline_at_initialization():
    torch.manual_seed(19)
    reference = SpeakerViews(3, 4, 6, 0.0, 0.0).eval()
    direct = model("direct").eval()
    latent = model().eval()
    x, h = torch.randn(2, 17, 15)
    q, v = reference(x, h)
    torch.testing.assert_close(direct(x, h)[0], q, atol=0, rtol=0)
    expect = lc.marginal(q, q, torch.eye(8) * 2.5)
    for got, ref in zip(latent.components(x, h), (expect, v, q), strict=True):
        assert torch.equal(got, ref)


def test_unobserved_actor_gradients_reach_both_parts():
    m = model()
    x, h = torch.randn(2, 9, 15)
    z, _ = m(x, h)
    loss = -z[:, 0].mean()
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
        for p in m.parameters()
    )


def test_permutation_keeps_domain_and_actor_and_is_deterministic():
    groups = np.repeat([3, 2, 1, 3], 16)
    codes = np.repeat([6, 7, 8, 8], 16)
    labels = np.tile(np.arange(16) % 6, 4)
    old = labels.copy()
    a = lc.permute(labels, codes, groups, 17)
    b = lc.permute(labels, codes, groups, 17)
    assert np.array_equal(old, labels) and np.array_equal(a, b) and not np.array_equal(a, old)
    assert not np.array_equal(a, lc.permute(labels, codes, groups, 18))
    for k in range(0, 64, 16):
        assert sorted(a[k : k + 16]) == sorted(labels[k : k + 16])


def test_no_change_in_other_speakers():
    y = np.tile(np.arange(6), 5)
    c = np.full(30, 6)
    a = np.repeat(np.arange(5), 6)
    shifted = y.copy()
    shifted[-6:] = 0
    assert np.array_equal(lc.permute(y, c, a, 74)[:-6], lc.permute(shifted, c, a, 74)[:-6])


@pytest.mark.parametrize(
    "bad", ["length", "actor", "codes", "float", "target", "visibility", "calm"]
)
def test_invalid_permutations(bad):
    y = np.array([0, 1, 2])
    d = np.array([6, 7, 8])
    a = np.array([10, 11, 12])
    if bad == "length":
        y = y[:1]
    elif bad == "actor":
        a = a[None, :]
    elif bad == "codes":
        d[0] = 5
    elif bad == "float":
        y = y.astype(float)
    elif bad == "target":
        y[-1] = 8
    elif bad == "visibility":
        y[0] = 7
    else:
        y[1] = 6
    with pytest.raises(ValueError):
        lc.permute(y, d, a, 7)


@pytest.mark.parametrize("kind,diag", [("both", 2.5), ("channel", -1.0), ("channel", float("inf"))])
def test_bad_network(kind, diag):
    with pytest.raises(ValueError):
        lc.ListenerChannel(3, 4, 6, 0.0, 0.0, kind, diag)
