import pytest
import torch

from inkling_duplex.context_bridge import Correction, exchange_context, variant
from inkling_duplex.timed_bridge import TimedBridge, validate_mask
from inkling_duplex.utterance_bridge import SlotConfig


def sample():
    torch.manual_seed(27283)
    x = torch.randn(4, 5, 1284)
    for i, length in enumerate([5, 3, 1, 4]):
        x[i, length:] = 0
        x[i, :length, -3] = 0.32
        x[i, :length, -4] = x[i, :length, -3].cumsum(0)
    return x


def original(x):
    return torch.cat([x[:, :, :320], x[:, :, -4:]], dim=-1)


def bridge(x):
    raw = original(x)
    base = TimedBridge.from_chunks(SlotConfig(324, 1, 32, 16, 7), raw, 0.13)
    return Correction.create(base, x)


def test_only_update_correction_and_recover_exact_prior():
    x = sample()
    b = bridge(x)
    mask = validate_mask(x)
    prior = b.anchor(original(x))
    assert torch.equal(b(x), prior)
    assert not any(p.requires_grad for p in b.anchor.parameters())
    step = torch.optim.AdamW(b.parameters(), lr=0.002)
    b(x)[mask].sum().backward()
    assert all(p.grad is None for p in b.anchor.parameters())
    step.step()
    output = b(x)
    assert not torch.equal(output, prior)
    assert torch.equal(output[~mask], prior[~mask])
    assert torch.equal(b(x, zero=True), prior)
    bound = prior[mask].square().mean(-1, keepdim=True).sqrt() * 0.5
    assert torch.all((output[mask] - prior[mask]).abs() <= bound + 1e-6)


def test_injects_only_at_native_pads_and_restores_no_backbone_weights():
    x = sample()
    b = bridge(x)
    ids = torch.tensor([[7] * length + [1] * (6 - length) for length in (5, 3, 1, 4)])
    embeds = torch.randn(4, 6, 16, dtype=torch.float16)
    out = b.inject(ids, embeds, x, zero=False)
    assert torch.equal(out, b.anchor.inject(ids, embeds, original(x)))
    assert torch.equal(out[ids != 7], embeds[ids != 7])
    with torch.no_grad():
        b.adjust[-2].weight.fill_(0.005)
    weights = b.export()
    assert not any(k.startswith("anchor.") for k in weights)
    restored = Correction.restore(b.anchor, weights)
    assert torch.equal(restored(x), b(x))
    assert torch.equal(restored.inject(ids, embeds, x, True), out)
    assert restored.train().training and not restored.anchor.training
    with pytest.raises(ValueError):
        restored.inject(torch.zeros_like(ids), embeds, x)
    with pytest.raises(ValueError):
        Correction.restore(b.anchor, weights | {"anchor.center": b.anchor.center})
    weights["scale"].zero_()
    with pytest.raises(ValueError):
        Correction.restore(b.anchor, weights)


def test_fit_only_on_nonpadding_frames_and_ignore_added_padding():
    x = sample()
    b = bridge(x)
    keep = validate_mask(x)
    observed = x[keep][:, 320:-4]
    torch.testing.assert_close(b.center, observed.mean(0))
    torch.testing.assert_close(b.scale, observed.std(0, correction=0))
    padded = torch.nn.functional.pad(x, (0, 0, 0, 5))
    with torch.no_grad():
        b.adjust[-2].weight.normal_()
    assert torch.equal(b(x), b(padded)[:, :5])
    assert not b(padded)[:, 5:].count_nonzero()
    assert torch.isfinite(bridge(x[:1, :1])(x)).all()
    invalid = x.clone()
    invalid[2, 4, 504] = 1
    with pytest.raises(ValueError):
        b(invalid)
    with pytest.raises(ValueError):
        bridge(x.double())
    with pytest.raises(ValueError):
        b(x[:, :, :-1])


@pytest.mark.parametrize("name", ["wide", "uniform", "random", "anchor", "speech", "timing"])
def test_exact_variant_mapping_and_immutable_anchor(name):
    x = sample()
    copy = x.clone()
    y = variant(x, name)
    assert torch.equal(x, copy)
    assert torch.equal(original(y), original(x))
    for index in range(5):
        position = 0 if name == "anchor" or (name == "speech" and index == 1) else index
        view = x[..., 320 + 192 * position : 512 + 192 * position]
        if name == "timing":
            view = x[..., -4:].repeat(1, 1, 48)
        assert torch.equal(y[..., 320 + 192 * index : 512 + 192 * index], view)
    with pytest.raises(ValueError):
        variant(x, "other")


def test_counterfactual_exchange_uses_nearest_normalized_centers_and_preserves_recipient_clock():
    x = sample()
    donors = torch.tensor([1, 0, 3, 2])
    y = exchange_context(x, donors)
    assert torch.equal(original(x), original(y))
    assert torch.equal(validate_mask(y), validate_mask(x))
    for i, indices in enumerate([[0, 0, 1, 2, 2], [0, 2, 4], [2], [0, 0, 0, 0]]):
        assert torch.equal(y[i, : len(indices), 320:-4], x[donors[i], indices, 320:-4])
    assert torch.equal(exchange_context(x, torch.arange(4)), x)
    for wrong in (donors[:-1], donors.int(), torch.tensor([0, 1, 1, 3])):
        with pytest.raises(ValueError):
            exchange_context(x, wrong)
