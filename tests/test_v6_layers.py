from pathlib import Path

import pytest
import torch

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_layers

    return v6_layers


def test_layer_observation_keeps_normalized_last_layer_and_strict_causality(module):
    torch.manual_seed(37)
    model = StreamingAffect(EncoderConfig(width=32, layers=3, heads=4)).eval()
    frames = torch.randn(3, 32, 42)
    result = module.layers(model, frames, [1, 2, 3])
    prefix = module.layers(model, frames[:, :12], [1, 2, 3])
    assert set(result) == {1, 2, 3}
    torch.testing.assert_close(result[3], model.encode(frames)[0])
    for depth, features in result.items():
        torch.testing.assert_close(features[:, :3], prefix[depth], atol=1e-5, rtol=2e-5)
    assert not torch.allclose(result[1], result[2])
    assert not any(layer._forward_hooks for layer in model.layers)


def test_layer_observation_rejects_wrong_contract(module):
    model = StreamingAffect(EncoderConfig(width=32, layers=3, heads=4))
    x = torch.randn(2, 16, 42)
    with pytest.raises(ValueError):
        module.layers(model, x, [1, 2, 3])
    model.eval()
    for depths in ([0], [4], [], [1, 1]):
        with pytest.raises(ValueError):
            module.layers(model, x, depths)
    with pytest.raises(ValueError):
        module.layers(model, x[:, :-1], [2])
    assert not any(layer._forward_hooks for layer in model.layers)
