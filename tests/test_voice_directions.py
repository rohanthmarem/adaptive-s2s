import pytest
import torch
from torch.nn import functional as F

from adaptive_s2s import gated_wave as wave
from adaptive_s2s import voice_directions as vectors


def test_directions_per_valid_frame_before_summary():
    x = torch.tensor([[[3.0, 4.0, 0.0], [0.0, 0.0, -13.0], [0.0, 0.0, 0.0]]])
    saved = x.clone()
    first = vectors.direction(x)
    torch.testing.assert_close(
        first, torch.tensor([[[0.6, 0.8, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 0.0]]])
    )
    assert torch.equal(x, saved)
    assert torch.equal(first, vectors.direction(x * 16))
    assert not torch.allclose(first.mean(1), vectors.direction(x.mean(1, keepdim=True))[:, 0])
    torch.testing.assert_close(first[:, :2].norm(dim=-1), torch.ones(1, 2))
    assert torch.count_nonzero(first[:, 2]) == 0


def test_output_angles_preserve_unnormalized_cosines():
    rng = torch.Generator().manual_seed(3712)
    a, b = [torch.randn(3, 20, 32, generator=rng) for _ in range(2)]
    u, v = map(vectors.direction, (a, b))
    torch.testing.assert_close((u * v).sum(-1), F.cosine_similarity(a, b, dim=-1))


@pytest.mark.parametrize(
    "bad",
    [
        torch.empty(1, 0, 6),
        torch.randn(2, 8),
        torch.ones(2, 4, 3, dtype=torch.int64),
        torch.zeros(1, 8, 4, dtype=torch.float16),
    ],
)
def test_only_nonempty_floating_frame_sequences(bad):
    with pytest.raises(ValueError):
        vectors.direction(bad)


@torch.inference_mode()
def test_real_cached_selection_preserves_prefix_and_normalizes_only_last_output():
    torch.manual_seed(42)
    geo = wave.Geometry(
        width=12, heads=3, groups=3, kernel=8, buckets=16, distance=48, taps=(8, 16, 20, 24), rank=2
    )
    ctx = wave.GatedContext(geo, causal=True).eval().requires_grad_(False)
    x = torch.randn(2, 16, 512)
    saved = x.clone()
    view = vectors.Selection(ctx)
    full = ctx(x.half().float())
    projected = view(x)
    assert view.layers == (8, 16, 24)
    assert torch.equal(x, saved)
    for i in (0, 1):
        assert torch.equal(full[i], projected[i])
    assert torch.equal(vectors.direction(full[-1]), projected[-1])
    assert not torch.equal(vectors.direction(full[-2]), projected[-1])
    assert torch.equal(full[-1], ctx(x.half().float())[-1])
    short = x.clone()
    short[:, 8:] = 0
    assert torch.equal(view(short)[2][:, :8], projected[2][:, :8])
    positions = torch.tensor([12, 8])
    for t in view(x, positions):
        assert not t[0, 12:].count_nonzero() and not t[1, 8:].count_nonzero()
    cached = []
    memory = previous = None
    for chunk in x.split(4, 1):
        expected, previous = ctx.step(chunk.half().float(), previous)
        output, memory = view.step(chunk, memory)
        assert torch.equal(output[-1], vectors.direction(expected[-1]))
        assert memory.offset == previous.offset
        assert torch.equal(memory.tail, previous.tail)
        for left, right in zip(memory.layers, previous.layers, strict=True):
            for a, b in zip(left, right, strict=True):
                assert torch.equal(a, b)
        cached.append(output)
    for i, v in enumerate(projected):
        torch.testing.assert_close(torch.cat([o[i] for o in cached], dim=1), v, rtol=0, atol=3e-5)


def test_reject_missing_coverage():
    geo = wave.Geometry(
        width=8, heads=2, groups=2, kernel=8, buckets=16, distance=48, taps=(8, 16, 24), rank=2
    )
    with pytest.raises(ValueError):
        vectors.Selection(wave.GatedContext(geo, causal=True))
