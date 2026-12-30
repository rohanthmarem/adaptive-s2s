from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from inkling_duplex.scope_router import ScopeRouter
from scripts import v6_scope_router_fit as fit
from scripts import v6_scope_router_tables as packets


def toy():
    memory = torch.zeros(4, 2, 1, 1024, dtype=torch.float16)
    memory[:, :, 0, 0] = torch.tensor([[1, -1], [1, -1], [-1, 1], [-1, 1]])
    valid = torch.ones(4, 2, 1, dtype=torch.bool)
    query = torch.ones(4, 1, 1024, dtype=torch.float16)
    match = torch.eye(2).repeat(2, 1).unsqueeze(1)
    return memory, valid, query, match, torch.zeros(4, dtype=torch.int64)


def hand_configured():
    model = ScopeRouter(seed=1).requires_grad_(False).eval()
    for p in model.parameters():
        p.zero_()
    model.evidence[0, 0] = 1
    model.mix[:, 0] = torch.tensor([1.0, -1.0])
    return model


def test_conflict_checkerboard_possible_by_construction_and_removed_by_ablations():
    reader = hand_configured()
    features = toy()
    reading = reader(*features)
    assert (reading.margin > 0).tolist() == [True, False, False, True]
    controls = reading.interventions()
    torch.testing.assert_close(controls["swap_values"], -reading.margin)
    torch.testing.assert_close(controls["uniform"], torch.zeros(4))
    torch.testing.assert_close(controls["drop_query"], reader(*features, use_query=False).margin)
    assert not controls["drop_query"].any()
    for code in (1, 2):
        changed = reader(*features[:-1], torch.full((4,), code, dtype=torch.int64))
        assert torch.equal(changed.scores, reading.scores)
        torch.testing.assert_close(changed.margin, (-1 if code == 1 else 1) * reading.margin)


def test_reader_has_no_sentence_position_or_current_to_value_path():
    reader = ScopeRouter(seed=111)
    hidden, mask, words, cross, cue = toy()
    a = reader(hidden, mask, words, cross, cue)
    b = reader(hidden.flip(1), mask.flip(1), words, cross.flip(-1), cue)
    torch.testing.assert_close(a.margin, b.margin)
    torch.testing.assert_close(a.scores, b.scores.flip(1))
    torch.testing.assert_close(a.values, b.values.flip(1))
    c = reader(hidden, mask, -words, -cross, cue)
    torch.testing.assert_close(a.values, c.values)
    torch.testing.assert_close(a.priority, c.priority)
    d = reader(hidden, mask, words, cross, cue, use_query=False)
    torch.testing.assert_close(d.scores, d.priority)


def test_loss_gradient_for_outcome_does_not_depend_on_support():
    reader = ScopeRouter(seed=111)
    logits = reader(*toy())
    target = torch.tensor([0, 1, 1, 0])
    losses = {}
    for arm in ("outcome", "routed"):
        losses[arm] = [
            torch.autograd.grad(fit.loss_for(arm, logits, target, ix), logits.scores, retain_graph=True)[0]
            for ix in (torch.zeros_like(target), torch.ones_like(target))
        ]
    assert torch.equal(*losses["outcome"])
    assert not torch.equal(*losses["routed"])


def test_checkpoint_shape_dtype_and_finite_guards():
    model = ScopeRouter(seed=44)
    assert sum(x.numel() for x in model.parameters()) == 15370
    state = model.export()
    frozen = ScopeRouter.restore(state, "cpu")
    assert not frozen.training and not any(p.requires_grad for p in frozen.parameters())
    assert torch.equal(frozen(*toy()).margin, model(*toy()).margin)
    for x in (torch.zeros(2), torch.zeros((), dtype=torch.float64), torch.tensor(float("nan"))):
        with pytest.raises(ValueError, match="checkpoint"):
            ScopeRouter.restore(state | {"bias": x}, "cpu")
    with pytest.raises(ValueError):
        model(*toy()[:-1], torch.full((4,), 3, dtype=torch.int64))
    bad = toy()
    bad[3][0, 0, 1] = torch.nan
    with pytest.raises(FloatingPointError):
        model(*bad)


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Identity() for _ in range(20))
        self.calls = []

    def forward(self, *, inputs_embeds, use_cache):
        assert not use_cache
        self.calls.append(inputs_embeds[:, :, 0].clone())
        for layer in self.layers:
            inputs_embeds = layer(inputs_embeds)
        return SimpleNamespace(last_hidden_state=inputs_embeds)


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Body()
        w = torch.eye(32, 1024).half()
        w[:, 0] = torch.arange(32) / 32
        self.embed = nn.Embedding.from_pretrained(w)
        self.eval()

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.embed


def tiny_table():
    slots = np.full((4, 5, 64), -1, dtype=np.int64)
    slots[:, :2, 0] = [[8, 7], [7, 8], [8, 9], [9, 8]]
    slots[:, 2, :2] = [10, 11]
    request = np.full((4, 64), -1, dtype=np.int64)
    request[:, 0] = [7, 8, 8, 9]
    return {
        "sentences": slots, "request": request,
        "cue": np.array([0, 1, 0, 1]), "ids": np.tile([1, 2, 3, 4, 5], (4, 1)),
        "prior": np.tile([False, False, True, False, False], (4, 1)),
        "current": np.tile([False, False, False, False, True], (4, 1)),
    }


def test_isolated_tap_and_matching_on_tiny_synthetic_frozen_decoder(monkeypatch):
    monkeypatch.setattr(fit.scope, "TOKENS", (1, 2))
    lm, table = TinyLM(), tiny_table()
    features = fit.extract(lm, lm.embed.weight, table)
    assert features.hidden.shape == (4, 2, 1024)
    assert features.indices[0].tolist() == features.indices[1].tolist()
    assert features.similarity.argmax(-1).flatten().tolist() == [0, 1, 0, 1]
    assert all(torch.equal(row[:, :2] * 32, torch.tensor([[1, 2]]).expand(len(row), 2)) for row in lm.model.calls)
    assert not lm.model.layers[19]._forward_hooks
    assert features.fingerprint() == fit.extract(lm, lm.embed.weight, table).fingerprint()
    assert not features.hidden.requires_grad and not features.query.requires_grad
    with pytest.raises(ValueError, match="blind"):
        fit.extract(lm, lm.embed.weight, table | {"support": np.zeros(4)})


def test_tiny_matched_fit_controls_and_restore(monkeypatch):
    monkeypatch.setattr(fit.scope, "TOKENS", (1, 2))
    monkeypatch.setattr(fit, "EPOCHS", 1)
    monkeypatch.setattr(fit, "SEEDS", (123,))
    lm, table = TinyLM(), tiny_table()
    features = fit.extract(lm, lm.embed.weight, table)
    target = np.array([False, True, True, False])
    original = features.fingerprint()
    states, stats = fit.fit(features, target, ~target, np.array([0, 1, 0, 1]))
    assert set(states) == set(stats) == set(fit.ARMS)
    assert all(group[0]["steps"] == 1 and group[0]["reload_exact"] for group in stats.values())
    first = fit.predict(states, features)
    second = fit.predict(states, features)
    assert all(np.array_equal(v, second[k]) for k, v in first.items())
    assert features.fingerprint() == original
    assert first["weights"].shape == (1, 4, 3)
    assert set(first).isdisjoint(packets.CONTROL)
    with pytest.raises(ValueError, match="arm"):
        fit.restore(states | {"bogus": []}, "cpu")
