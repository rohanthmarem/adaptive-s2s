import pytest
import torch

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect


@pytest.fixture
def model():
    with torch.random.fork_rng():
        torch.manual_seed(12)
        return StreamingAffect(EncoderConfig(width=32, layers=2)).eval()


@torch.no_grad()
def test_chunked_matches_full_despite_future_and_padding(model):
    x = torch.randn(2, 256, 42)
    h, _ = model.encode(x)
    state = None
    steps = []
    for chunk in x.split([4, 64, 12, 172, 4], dim=1):
        step, state = model.encode(chunk, state)
        steps.append(step)
    torch.testing.assert_close(torch.cat(steps, 1), h, atol=2e-6, rtol=1e-5)
    assert state[0].keys.shape[2] == 64
    assert state[0].past.shape[-1] == model.cfg.kernel - 1
    x[:, 128:] = 100 * torch.randn_like(x[:, 128:])
    h2, _ = model.encode(x)
    torch.testing.assert_close(h[:, :32], h2[:, :32])
    mask = torch.arange(64)[None, :] < 32
    torch.testing.assert_close(model.pool(h, mask), model.pool(h2[:, :32], mask[:, :32]))


@torch.no_grad()
def test_full_turn_reaches_before_tcn_window(model):
    x = torch.randn(1, 256, 42)
    h, _ = model.encode(x)
    x[:, :20] = 0
    altered, _ = model.encode(x)
    assert not torch.allclose(h[:, -1], altered[:, -1])


def test_whole_ticks_and_consistent_caches(model):
    with pytest.raises(ValueError):
        model.encode(torch.randn(2, 11, 42))
    with pytest.raises(ValueError):
        model.encode(torch.randn(2, 12, 42), ())
    with pytest.raises(ValueError):
        EncoderConfig(width=31)


def test_training_path_and_size(model):
    x = torch.randn(2, 24, 42)
    real = torch.arange(6)[None, :] < torch.tensor([1, 6])[:, None]
    logits, listener, embedding = model(x, real)
    assert embedding.shape == (2, 64)
    (logits + listener).sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert 5_000_000 < sum(p.numel() for p in StreamingAffect().parameters()) < 10_000_000
