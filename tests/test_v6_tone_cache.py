from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from inkling_duplex.tone_readout import ToneReadout
from scripts import v6_tone_cache as cache


class Decoder(nn.Module):
    def __init__(self, leak=False, break_cache=False):
        super().__init__()
        self.embed = nn.Embedding(23, 6)
        self.head = nn.Linear(6, 23, bias=False)
        self.head.weight = self.embed.weight
        self.leak = leak
        self.break_cache = break_cache
        self.calls = []

    def get_output_embeddings(self):
        return self.head

    def get_input_embeddings(self):
        return self.embed

    def model(self, inputs_embeds, *, use_cache, cache=None):
        self.calls.append((use_cache, inputs_embeds.shape[:2]))
        hidden = inputs_embeds.float().cumsum(1)
        if cache is not None:
            hidden += cache
        if self.leak:
            hidden += hidden[:, -1:]
        memory = hidden[:, -1:] if use_cache and not self.break_cache else None
        return SimpleNamespace(last_hidden_state=hidden.to(inputs_embeds.dtype), cache=memory)


@pytest.fixture
def frozen():
    with torch.random.fork_rng():
        torch.manual_seed(5)
        return Decoder().half().requires_grad_(False).eval()


@pytest.fixture
def packed():
    prompts = torch.tensor([[4, 2, 1, 6], [5, 8, -1, -1]])
    targets = torch.tensor(
        [
            [[7, 8, 2, -1], [7, 4, 9, 2], [6, 2, -1, -1], [11, 9, 2, -1]],
            [[4, 2, -1, -1], [5, 4, 9, 2], [10, 2, -1, -1], [12, 9, 13, 2]],
        ]
    )
    return prompts, targets, torch.tensor([2, 4, 5, 7, 17, 20])


def module():
    layer = ToneReadout(6, 2, 6, 7)
    with torch.no_grad():
        layer.B.copy_(torch.arange(12).reshape(6, 2).float() / 3)
    return layer


def dense(lm, packed, editor):
    prompts, targets, support = packed
    matrix = torch.zeros(2, 4, 4, 4)
    for i in range(len(prompts)):
        q = prompts[i][prompts[i] >= 0]
        for j, t in enumerate(targets[i]):
            y = t[t >= 0]
            full = lm.embed(torch.cat((q, y[:-1])))
            h = full.float().cumsum(0).half()[len(q) - 1 :]
            z = lm.head(h).float()[:, None].repeat(1, 4, 1)
            if editor is not None:
                z[:, :, support] += editor(h)
            for k, token in enumerate(y):
                matrix[i, :, j, k] = z[k].log_softmax(-1)[:, token]
    return matrix


@pytest.mark.parametrize("batch,chunk", [(1, 1), (3, 7), (4, 128)])
def test_exact_normalization_reordered_queries_and_gradient(frozen, packed, batch, chunk):
    bank = cache.build(frozen, *packed, pad=0, batch=batch, chunk=chunk)
    assert bank.hidden.shape == (int((packed[1] >= 0).sum()), 6)
    assert bank.base.shape == (len(bank.hidden), 6)
    assert bank.hidden.dtype == bank.base.dtype == torch.float16
    assert bank.max_error < 1e-4 and not bank.base.requires_grad
    adapter = module()
    ids = torch.tensor([1, 0])
    ref = dense(frozen, packed, adapter)
    steps = bank.tokens(adapter, ids)
    torch.testing.assert_close(steps, ref[ids], rtol=1e-5, atol=1e-5)
    observed = bank.scores(adapter, ids)
    expected = ref[ids].sum(3) / (packed[1][ids] >= 0).sum(2)[:, None, :]
    torch.testing.assert_close(observed, expected)
    grad = torch.autograd.grad(observed.sum(), tuple(adapter.parameters()))
    direct = torch.autograd.grad(expected.sum(), tuple(adapter.parameters()))
    for a, b in zip(grad, direct, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    assert all(p.grad is None for p in frozen.parameters())


def test_zero_output_matches_identity_not_cross_row_rounding(frozen, packed):
    bank = cache.build(frozen, *packed, pad=0, batch=4, chunk=6)
    zero = bank.tokens(None, torch.tensor([0, 1]))
    assert torch.equal(zero, zero[:, :1].expand_as(zero))
    torch.testing.assert_close(zero, dense(frozen, packed, None), atol=1e-5, rtol=0)
    layer = ToneReadout(6, 2, 6, 7)
    torch.testing.assert_close(zero, bank.tokens(layer, torch.tensor([0, 1])), atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    "issue",
    [
        "gap",
        "empty",
        "single",
        "nonlong",
        "no_prompt",
        "outside",
        "duplicate",
        "negative",
        "head",
        "train",
        "grad",
        "unstable",
    ],
)
def test_invalid_cache_inputs_stop(frozen, packed, issue):
    prompts, targets, support = [x.clone() for x in packed]
    if issue == "gap":
        targets[0, 0, 1] = -1
    if issue == "empty":
        targets[1, 0, :] = -1
    if issue == "single":
        targets = targets[:, :1]
    if issue == "nonlong":
        prompts = prompts.int()
    if issue == "no_prompt":
        prompts[0, :] = -1
    if issue == "outside":
        targets[1, 0, 0] = 23
    if issue == "duplicate":
        support[1] = support[0]
    if issue == "negative":
        support[1] = -1
    if issue == "head":
        frozen.head.weight = nn.Parameter(frozen.head.weight.clone(), requires_grad=False)
    if issue == "train":
        frozen.train()
    if issue == "grad":
        frozen.embed.weight.requires_grad_(True)
    if issue == "unstable":
        frozen.embed.weight[0, 0] = torch.nan
    with pytest.raises((ValueError, FloatingPointError)):
        cache.build(frozen, prompts, targets, support, pad=0, batch=2, chunk=8)


def test_cache_proof_exercises_suffix_and_incremental_parity(frozen, packed):
    out = cache.fidelity(frozen, packed[0][0], packed[1][0], 0.02)
    assert out["incremental"] <= 0.02 and out["suffix"] <= 0.02
    assert out["first_token_match"] is True
    assert any(cached and size[1] == 1 for cached, size in frozen.calls)


@pytest.mark.parametrize("problem", ["leak", "break_cache"])
def test_causal_probe_rejects_broken_decoder(frozen, packed, problem):
    setattr(frozen, problem, True)
    with pytest.raises(ValueError):
        cache.fidelity(frozen, packed[0][0], packed[1][0], 0.02)


def test_indexed_rows_disallow_implicit_broadcast(frozen, packed):
    bank = cache.build(frozen, *packed, pad=0, batch=1, chunk=12)
    for ids in (torch.tensor([[-1]]), torch.tensor([0.0]), torch.tensor([], dtype=torch.long)):
        with pytest.raises(ValueError):
            bank.tokens(None, ids)
    broken = replace(bank, positions=torch.full_like(bank.positions, 999))
    with pytest.raises(ValueError):
        broken.validate()
