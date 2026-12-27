from dataclasses import replace

import pytest
import torch

from adaptive_s2s.listener_growth import grow
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect


def model(pool=24, width=32):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7094)
        net = (
            StreamingAffect(
                EncoderConfig(
                    features=7,
                    width=width,
                    layers=2,
                    heads=2,
                    pool_width=pool,
                    dropout=0.26,
                    kernel=3,
                )
            )
            .double()
            .eval()
        )
        with torch.no_grad():
            net.center.normal_()
            net.scale.uniform_(0.7, 1.4)
            for name, param in net.named_parameters():
                if "norm" in name or "adapter.down" in name or "output" in name:
                    param.add_(0.13 * torch.randn_like(param))
    return net


def features():
    rng = torch.Generator().manual_seed(630)
    return torch.randn((4, 36, 7), generator=rng, dtype=torch.float64), torch.arange(
        9
    ) < torch.tensor([9, 4, 1, 7])[:, None]


@pytest.mark.parametrize("pool", [0, 24])
def test_grown_network_preserves_predictions_and_reload(pool):
    parent = model(pool)
    frames, valid = features()
    before = parent(frames, valid)
    rng = torch.get_rng_state()
    child = grow(parent, seed=801)
    assert torch.equal(torch.get_rng_state(), rng)
    assert child.cfg == replace(parent.cfg, width=64, heads=4, pool_width=pool * 2)
    assert not child.training
    for a, b in zip(parent.parameters(), child.parameters(), strict=True):
        assert a.data_ptr() != b.data_ptr()
        assert a.requires_grad == b.requires_grad
    replica = StreamingAffect(child.cfg).double().eval()
    replica.load_state_dict(child.state_dict(), strict=True)
    for candidate in (child, replica):
        outputs = candidate(frames, valid)
        for a, b in zip(before[:2], outputs[:2], strict=True):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-6)
        grouped = before[2].unflatten(-1, (2, -1))
        torch.testing.assert_close(
            outputs[2], grouped.repeat(1, 1, 2).flatten(1), atol=2e-6, rtol=1e-6
        )
    for a, b in zip(before, parent(frames, valid), strict=True):
        assert torch.equal(a, b)


def test_state_is_repeated_for_each_head_and_causal_chunk():
    parent = model()
    child = grow(parent, seed=911)
    frames = features()[0]
    cache = wide_cache = None
    all_ticks = []
    for piece in frames.split([4, 20, 12], dim=1):
        h, cache = parent.encode(piece, cache)
        w, wide_cache = child.encode(piece, wide_cache)
        torch.testing.assert_close(w, h.repeat(1, 1, 2), atol=2e-12, rtol=2e-12)
        for layer, wide in zip(cache, wide_cache, strict=True):
            for x, y in zip(layer, wide, strict=True):
                torch.testing.assert_close(y, torch.cat([x, x], 1), atol=2e-12, rtol=2e-12)
        all_ticks.append(w)
    torch.testing.assert_close(
        child.encode(frames)[0], torch.cat(all_ticks, 1), atol=2e-12, rtol=2e-12
    )


def test_splits_diversify_gradients_and_are_replayable():
    parent = model()
    parent.frame[0].bias.requires_grad_(False)
    child = grow(parent, seed=313)
    assert not child.frame[0].bias.requires_grad
    assert torch.equal(child.down[0].weight, grow(parent, seed=313).down[0].weight)
    assert not torch.equal(child.down[0].weight, grow(parent, seed=314).down[0].weight)
    values = child(*features())
    (values[0] + values[1]).square().sum().backward()
    left, right = child.frame[0].weight.grad.chunk(2)
    assert torch.isfinite(left).all() and not torch.allclose(left, right)
    assert all(param.grad is None for param in parent.parameters())


def test_configuration_with_uneven_quarters_cannot_be_doubled():
    with pytest.raises(ValueError, match="quarter"):
        grow(model(width=30), seed=53)
