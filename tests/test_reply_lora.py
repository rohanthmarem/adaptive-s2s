import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from inkling_duplex.reply_lora import LowRank, ReplyAdapters, layout

OPTIONS = json.loads(Path("experiments/encoder_v6/reply_lora_plan.json").read_bytes())["train"]


def toy():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.set_num_threads(1)
    torch.manual_seed(205)
    model = (
        Qwen3_5ForCausalLM(
            Qwen3_5TextConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                linear_num_key_heads=1,
                linear_num_value_heads=2,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                layer_types=["linear_attention", "full_attention"],
            )
        )
        .eval()
        .requires_grad_(False)
    )
    return model


def logits(model):
    ids = torch.tensor([[1, 3, 7, 12, 19, 2], [1, 3, 7, 12, 20, 2]])
    return model(input_ids=ids, use_cache=False).logits


def test_rank_function_matches_materialized_delta():
    for dtype in (torch.float32, torch.bfloat16):
        layer = LowRank(5, 9, rank=2, alpha=6, generator=torch.Generator().manual_seed(3))
        x = torch.randn(2, 3, 5, dtype=dtype, requires_grad=True)
        assert not layer(x).count_nonzero()
        with torch.no_grad():
            layer.b.normal_()
        got = layer(x)
        matrix = 3 * layer.b @ layer.a
        expected = x.float() @ matrix.T
        assert got.dtype == dtype
        torch.testing.assert_close(
            got.float(),
            expected,
            **({"atol": 0.08, "rtol": 0.03} if dtype == torch.bfloat16 else {}),
        )
        got.float().sum().backward()
        assert all(t.grad is not None and t.grad.norm() > 0 for t in (layer.a, layer.b, x))


def test_identical_initial_logits_adapt_both_block_types_detach_restore():
    lm = toy()
    initial = deepcopy(lm.state_dict())
    base = logits(lm)
    state = torch.random.get_rng_state()
    a = ReplyAdapters(lm, OPTIONS)
    b = ReplyAdapters(lm, OPTIONS)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    assert len(a.branches) == 8
    assert len(list(a.parameters())) == 16
    assert set(a.names) == {
        f"{i}.{nm}"
        for i, kind in enumerate(("linear_attention", "full_attention"))
        for nm in OPTIONS["targets"][kind]
    }
    optimizer = torch.optim.AdamW(a.parameters(), lr=0.01)
    with a.connected(lm):
        assert torch.equal(base, logits(lm))
        with pytest.raises(RuntimeError, match="connected"), b.connected(lm):
            pytest.fail("two adapters attached")
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss = logits(lm)[:, -1, 4].sum()
            loss.backward()
            assert a.coverage() == [True] * 8
            optimizer.step()
        assert all(t.grad is not None and t.grad.norm() > 0 for t in a.parameters())
        committed = a.export()
        learned = logits(lm).detach()
        assert not torch.equal(base, learned)
    assert torch.equal(base, logits(lm))
    assert all(v.grad is None for v in lm.parameters())
    assert initial.keys() == lm.state_dict().keys()
    assert all(torch.equal(v, lm.state_dict()[k]) for k, v in initial.items())
    with torch.no_grad():
        next(a.parameters()).fill_(0)
    b.load_export(committed)
    with pytest.raises(LookupError), b.connected(lm):
        assert torch.equal(learned, logits(lm))
        raise LookupError
    assert torch.equal(base, logits(lm))


def test_incompatible_backbones_and_bad_payloads_are_rejected():
    lm = toy()
    with pytest.raises(ValueError):
        layout(lm.train(), OPTIONS["targets"])
    lm.eval()
    with pytest.raises(ValueError):
        layout(lm.requires_grad_(True), OPTIONS["targets"])
    lm.requires_grad_(False)
    branches = ReplyAdapters(lm, OPTIONS)
    record = branches.export()
    for field, value in (("names", list(reversed(branches.names))), ("alpha", 1.5), ("rank", 3)):
        with pytest.raises(ValueError):
            branches.load_export(record | {field: value})
    weights = record["weights"]
    weights[next(iter(weights))].fill_(float("nan"))
    with pytest.raises(ValueError):
        branches.load_export(record)
    lm.model.layers[1].self_attn.v_proj = None
    with pytest.raises(ValueError):
        layout(lm, OPTIONS["targets"])
