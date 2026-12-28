import types

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from inkling_duplex import word_bridge as bridge


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(48, 18)
        self.head = nn.Linear(18, 48, bias=False)
        self.calls = 0

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.head

    def model(self, inputs_embeds, use_cache):
        assert not use_cache
        self.calls += 1
        shift = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
        return types.SimpleNamespace(
            last_hidden_state=(inputs_embeds * (1.0 + shift)[None, :, None]).cumsum(dim=1)
        )


def bundle():
    cfg = {
        "embedding_dimension": 18,
        "hidden": 14,
        "audio_start_pad_end": [24, 25, 26],
        "scale": 0.035,
        "seed": 3912,
        "pad": 47,
        "choices": [6, 7, 8],
    }
    tokens = torch.tensor(
        [
            [*[v for i in range(5) for v in (i + 1, 24, 25, 26)], 22, 47],
            [*[v for i in range(5) for v in (i + 1, 24, 25, 26)], 12, 6],
        ]
    )
    x = torch.tensor([[1.0, 2.0, 3.0, 2.0, -1.0], [-1.0, 0.0, -1.0, 3.0, 0.0]])
    return cfg, tokens, x


def test_native_zero_is_exact_and_scalar_maps_to_its_own_slot_only():
    cfg, ids, values = bundle()
    a = bridge.StressBridge(cfg)
    model = LM().eval().requires_grad_(False)
    embeds = model.embedding(ids)
    with torch.no_grad():
        assert torch.equal(a(ids, embeds, torch.zeros_like(values)), embeds)
        out = a(ids, embeds, values)
        assert torch.equal(out[ids != 25], embeds[ids != 25])
        x2 = values.clone()
        x2[0, 2] = -0.01
        out2 = a(ids, embeds, x2)
        assert (out != out2).any(-1).nonzero().tolist() == [[0, 10]]
        assert torch.equal(out, bridge.StressBridge(cfg)(ids, embeds, values))
        assert torch.equal(out[0, 10], out[1, 14])
        assert a(ids, embeds.half(), values).dtype == torch.float16
    y = a(ids, embeds, values.requires_grad_(True))
    y.square().sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in a.parameters()
    )
    assert not values.grad.isnan().any() and values.grad.abs().sum() > 0


def test_wrong_slot_or_insufficient_inference_inputs_fail_before_the_model():
    cfg, ids, values = bundle()
    a = bridge.StressBridge(cfg)
    model = LM().eval().requires_grad_(False)
    for pos in [1, 2, 3, 21]:
        corrupt = ids.clone()
        corrupt[0, pos] = 25
        if pos == 2:
            corrupt[0, pos] = 15
        with pytest.raises(ValueError):
            bridge.scores(model, corrupt, a, values)
    for bad in [values[:1], values[:, :-1], values + torch.nan, values + torch.inf, values + 10]:
        with pytest.raises(ValueError):
            bridge.scores(model, ids, a, bad)
    malformed = ids.clone()
    malformed[0, 0] = 47
    with pytest.raises(ValueError):
        bridge.scores(model, malformed, a, values)
    assert model.calls == 0


def test_frozen_native_full_head_parity_batched_and_unpadded():
    cfg, ids, values = bundle()
    model = LM().eval().requires_grad_(False)
    bridge_model = bridge.StressBridge(cfg)
    observed = bridge.scores(model, ids, bridge_model, values)
    assert observed.shape == (2, 48)
    for i, n in enumerate([21, 22]):
        actual = bridge.scores(model, ids[i : i + 1, :n], bridge_model, values[i : i + 1])
        torch.testing.assert_close(actual[0], observed[i])
    off = bridge.scores(model, ids, bridge_model, values * 0)
    raw = model.model(model.embedding(ids), False).last_hidden_state[[0, 1], [20, 21]]
    assert torch.equal(off, model.head(raw))


def test_preference_matches_independent_swaps_and_excludes_invariants():
    cfg, _, _ = bundle()
    target = torch.tensor([0, 1, 1, 2, 0, 0, 2, 2])
    scores = torch.randn(8, 48, requires_grad=True)
    choices = torch.tensor(cfg["choices"])
    output = bridge.loss(scores, target, choices, 0.35)
    y = choices[target]
    expected = F.cross_entropy(scores, y)
    margins = []
    for a, b in ((0, 1), (2, 3)):
        margins.append(
            ((scores[a, y[a]] - scores[a, y[b]]) + (scores[b, y[b]] - scores[b, y[a]])) * 0.5
        )
    expected = expected + 0.35 * F.softplus(-torch.stack(margins)).mean()
    torch.testing.assert_close(output, expected)
    output.backward()
    assert scores.grad.isfinite().all()
    torch.testing.assert_close(
        bridge.loss(scores, target, choices, 0.0), F.cross_entropy(scores.detach(), y)
    )
    for bad in (target[:-1], target + 5, target * 0):
        with pytest.raises(ValueError):
            bridge.loss(scores, bad, choices, 0.35)
