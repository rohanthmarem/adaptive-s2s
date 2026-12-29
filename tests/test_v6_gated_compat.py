import pytest
import torch

from scripts import v6_gated_compat as proof


def test_stem_retains_only_pretrained_convolutions_and_feature_norms():
    old = proof.CausalSpeechStem()
    state = {}
    for i, (conv, norm) in enumerate(zip(old.convs, old.norms, strict=True)):
        key = f"feature_extractor.conv_layers.{i}."
        state[key + "conv.weight"] = conv.weight
        state[key + "layer_norm.weight"] = norm.weight
        state[key + "layer_norm.bias"] = norm.bias
    x = torch.randn(2, 1280)
    model = proof.stem(state)
    assert all(not p.requires_grad for p in model.parameters())
    assert torch.equal(model.features(x)[0], old.features(x)[0])
    state[key + "layer_norm.weight"] = torch.full((512,), torch.nan)
    with pytest.raises(ValueError):
        proof.stem(state)
    del state[key + "layer_norm.weight"]
    with pytest.raises(ValueError):
        proof.stem(state)


def test_compatibility_gaps_are_checked_at_every_tap():
    a = [torch.ones(2, 2), torch.zeros(1)]
    b = [a[0] + 1, a[1]]
    assert proof.gaps(a, b, 1) == [1.0, 0.0]
    for xs in (b[:1], [a[0].flatten(), a[1]], [a[0], torch.tensor([float("nan")])]):
        with pytest.raises(ValueError):
            proof.gaps(a, xs, 1)
    with pytest.raises(ValueError):
        proof.gaps(a, b, 0.99)


def test_registered_checkpoint_and_conversion():
    plan = proof.protocol()
    assert plan["context"]["depth"] == 16
    assert plan["training"]["seed"] == 62713
    assert plan["checks"]["exact_future"]
