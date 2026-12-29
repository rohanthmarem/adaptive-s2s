from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from adaptive_s2s import deep_voice as deep
from adaptive_s2s import gated_wave as wave


def fixture():
    torch.manual_seed(371)
    shape = wave.Geometry(
        stem=4,
        width=16,
        groups=4,
        heads=2,
        kernel=8,
        buckets=8,
        distance=16,
        taps=(1, 2, 3, 4),
        rank=2,
    )
    teacher = wave.GatedContext(shape).requires_grad_(False).eval()
    prior = wave.GatedContext(replace(shape, taps=(1, 2))).requires_grad_(False).eval()
    prior.load_state_dict(
        {k: v for k, v in teacher.state_dict().items() if k in prior.state_dict()}
    )
    prior = wave.convert(prior)
    updates = {k: t.detach().clone() + 1e-3 for k, t in prior.named_parameters() if t.requires_grad}
    wave.load_adaptation(prior, updates)
    prior.requires_grad_(False).eval()
    x = torch.randn(4, 12, shape.stem)
    n = torch.tensor([4, 8, 12, 12])
    return teacher, prior, updates, x, n


def test_shared_history_and_suffix_reproduce_full_depth():
    teacher, prior, updates, x, n = fixture()
    net = deep.extend(teacher, updates, 2)
    prefix, tail = deep.split(net, 2)
    assert not prefix.training and not any(t.requires_grad for t in prefix.parameters())
    assert prefix.shape == prior.shape
    a, b = prefix(x, n)
    old = prior(x, n)
    assert torch.equal(old[0], a) and torch.equal(old[1], b)
    upper = tail(b, deep.attention(prefix, b, n))
    whole = net(x, n)
    assert len(whole) == 4 and len(upper) == 2
    assert all(torch.equal(a, c) for a, c in zip((a, b, *upper), whole, strict=True))
    assert all(torch.equal(t[0, 4:], torch.zeros_like(t[0, 4:])) for t in upper)
    with torch.no_grad():
        whole = net(x, n)
        z = x.clone()
        z[:, 8:] = 5000
        after = net(z, n)
        for base, later in zip(whole, after, strict=True):
            assert torch.equal(base[:, :8], later[:, :8])
        padded = x.clone()
        padded[0, 4:] = 1000
        assert torch.equal(whole[-1], net(padded, n)[-1])


def test_trains_top_only_and_reloads_without_extra_modules():
    teacher, prior, updates, x, n = fixture()
    net = deep.extend(teacher, updates, 2)
    frozen = deepcopy(teacher.state_dict())
    expected = deepcopy(net.state_dict())
    prefix, tail = deep.split(net, 2)
    last = prefix(x, n)[-1]
    pred = tail(last, deep.attention(prefix, last, n))
    targets = teacher(x, n)[-2:]
    head = deep.Head(16)
    params = [p for p in (*tail.parameters(), *head.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.003)
    labels = torch.tensor([0, 3, 4, 7])
    widths = torch.tensor([6, 6, 8, 8])
    loss = deep.match(pred, targets, n) + 0.2 * deep.classify(
        head(pred[-1], n), labels, widths, True
    )
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    assert all(p.grad is None for p in (*prefix.parameters(), *teacher.parameters()))
    assert all(
        name.startswith(("blocks.2.", "blocks.3."))
        for name, p in net.named_parameters()
        if p.requires_grad
    )
    assert all(
        not p.requires_grad
        for name, p in net.named_parameters()
        if name.endswith(("q.weight", "outer.bias"))
    )
    opt.step()
    assert all(torch.equal(frozen[k], v) for k, v in teacher.state_dict().items())
    altered = {k for k, v in net.state_dict().items() if not torch.equal(v, expected[k])}
    assert len(altered) > 12 and all(k.startswith(("blocks.2.", "blocks.3.")) for k in altered)
    other = deep.extend(teacher, updates, 2)
    weights = {k: v.detach().clone() for k, v in net.named_parameters() if v.requires_grad}
    wave.load_adaptation(other, weights)
    assert all(torch.equal(a, b) for a, b in zip(net(x, n), other(x, n), strict=True))
    assert torch.equal(prior(x, n)[-1], last)
    merged = wave.merge(other)
    assert torch.allclose(net(x, n)[-1], merged(x, n)[-1], atol=2e-5, rtol=0)
    ticks = []
    state = None
    for chunk in x.split(4, dim=1):
        out, state = merged.step(chunk, state)
        ticks.append(out[-1])
    assert torch.allclose(torch.cat(ticks, dim=1), net(x)[-1], atol=2e-5, rtol=0)


@pytest.mark.parametrize("error", ["extra", "missing", "nan", "wrong_cut", "teacher", "causal"])
def test_invalid_prefix_or_change_in_source(error):
    teacher, earlier, values, *_ = fixture()
    cut = 2
    if error == "extra":
        values["blocks.3.ff_norm.weight"] = torch.ones(16)
    elif error == "missing":
        del values["bias.weight"]
    elif error == "nan":
        values["bias.weight"][0, 0] = float("nan")
    elif error == "wrong_cut":
        cut = 4
    elif error == "teacher":
        teacher.requires_grad_(True)
    else:
        teacher = earlier.requires_grad_(False)
    with pytest.raises(ValueError):
        deep.extend(teacher, values, cut)


def test_target_margin_and_inactive_class_gradients():
    z = torch.tensor(
        [
            [1.0, 3.0, 2.0, 0.0, 0.0, 0.0, 1000.0, -50.0],
            [4.0, 1.0, 2.0, 1.0, 0.0, 2.0, 3000.0, -10.0],
            [1.0, 2.0, 0.0, 1.0, 0.0, 0.0, 2.0, 3.0],
            [0.0, 0.0, 1.0, 1.0, 2.0, 1.0, 1.0, -1.0],
        ],
        requires_grad=True,
    )
    labels = torch.tensor([1, 0, 7, 4])
    widths = torch.tensor([6, 6, 8, 8])
    ce = (F.cross_entropy(z[:2, :6], labels[:2]) + F.cross_entropy(z[2:], labels[2:])) / 2
    assert torch.allclose(deep.classify(z, labels, widths, False), ce)
    relative = F.softplus(-torch.tensor([(3 - 1 + 4 - 1) / 2, (3 - 0 + 2 + 1) / 2])).mean()
    loss = deep.classify(z, labels, widths, True)
    assert torch.allclose(loss, (ce + relative) / 2)
    swapped = torch.tensor([0, 1, 4, 7])
    assert loss < deep.classify(z, swapped, widths, True)
    offsets = torch.tensor([[40.0, -30.0, 5.0, 7.0, 8.0, 0.0, 12.0, 22.0]]).expand_as(z)
    cross = deep.classify(z + offsets, labels, widths, True)
    assert torch.allclose(
        2 * cross - deep.classify(z + offsets, labels, widths, False), relative, atol=1e-5
    )
    loss.backward()
    assert torch.count_nonzero(z.grad[:2, 6:]) == 0 and torch.isfinite(z.grad).all()
    assert torch.count_nonzero(z.grad[2:, 6:]) == 4


@pytest.mark.parametrize(
    "change", ["same", "head", "labels", "width", "mixed", "odd", "too_large", "invalid_label"]
)
def test_pair_contract(change):
    labels = torch.tensor([2, 1])
    widths = torch.tensor([6, 6])
    z = torch.randn(2, 8)
    if change == "same":
        labels[0] = 1
    elif change == "head":
        z = z[:, :7]
    elif change == "labels":
        labels = labels.float()
    elif change == "width":
        widths[1] = 5
    elif change == "mixed":
        widths[1] = 8
    elif change == "odd":
        labels, widths, z = labels[:1], widths[:1], z[:1]
    elif change == "too_large":
        widths.fill_(9)
    else:
        labels[1] = 6
    with pytest.raises(ValueError):
        deep.classify(z, labels, widths, True)


def test_singleton_batch_covers_both_corpora_without_pair_loss():
    x = torch.randn(2, 8)
    labels = torch.tensor([4, 6])
    widths = torch.tensor([6, 8])
    expected = (F.cross_entropy(x[:1, :6], labels[:1]) + F.cross_entropy(x[1:], labels[1:])) / 2
    assert torch.allclose(deep.classify(x, labels, widths, False), expected)


def test_distillation_uses_clip_means_masks_and_both_layers():
    x = torch.randn(2, 8, 16)
    n = torch.tensor([4, 8])
    a = x.clone()
    a[0, 4:] = 2000
    b = x.clone()
    b[1] = -b[1]
    assert deep.match((a, x), (x, x), n).abs().item() < 1e-6
    assert deep.match((a, b), (x, x), n).item() == pytest.approx(0.5, abs=1e-6)
    assert deep.match((b, a), (x, x), n).item() == pytest.approx(0.5, abs=1e-6)
    assert deep.match((b, b), (x, x), n).item() == pytest.approx(1, abs=1e-6)
    with pytest.raises(ValueError):
        deep.match((x,), (x, x), n)
    head = deep.Head(16)
    assert torch.equal(head(x, n), head(a, n))
    t = torch.ones(2, 8, 16, requires_grad=True)
    head(t, n).square().sum().backward()
    assert torch.isfinite(t.grad).all() and not t.grad[0, 4:].any()


@pytest.mark.parametrize("failure", ["unaligned", "empty", "past_end", "integer", "size"])
def test_lengths_rejected(failure):
    teacher, _, updates, x, n = fixture()
    net = deep.extend(teacher, updates, 2)
    prefix, _ = deep.split(net, 2)
    last = prefix(x, n)[-1]
    if failure == "unaligned":
        n[1] = 6
    elif failure == "empty":
        n[0] = 0
    elif failure == "past_end":
        n[-1] = 16
    elif failure == "integer":
        n = n.float()
    else:
        last = last[:, :8, :8]
    with pytest.raises(ValueError):
        deep.attention(prefix, last, n)
