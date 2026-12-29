import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from inkling_duplex.reversal import Reversal
from scripts import v6_reversal_eval as ev
from scripts import v6_reversal_fit as fit


class Counter(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.missing_cache = False

    def forward(self, *, inputs_embeds, cache, use_cache):
        if not use_cache or torch.is_grad_enabled():
            raise AssertionError("Expected cached inference")
        ids = inputs_embeds.argmax(-1)[0].tolist()
        self.calls.append((ids, cache is None))
        if cache is not None and ids != [cache]:
            raise AssertionError("Stale cache or wrong next input")
        return SimpleNamespace(
            last_hidden_state=inputs_embeds.roll(1, -1),
            cache=None if self.missing_cache else (ids[-1] + 1) % inputs_embeds.shape[-1],
        )


def counter(vocab=16):
    embed = nn.Embedding.from_pretrained(torch.eye(vocab))
    head = nn.Linear(vocab, vocab, bias=False)
    head.weight = embed.weight
    return SimpleNamespace(
        model=Counter(),
        get_input_embeddings=lambda: embed,
        get_output_embeddings=lambda: head,
    )


def tiny():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(641)
        config = Qwen3_5TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=24,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            layer_types=["full_attention"] * 22 + ["linear_attention", "full_attention"],
            tie_word_embeddings=True,
            pad_token_id=0,
            eos_token_id=2,
        )
        lm = Qwen3_5ForCausalLM(config).eval().requires_grad_(False)
        weight = lm.get_input_embeddings().weight
        weight.copy_(F.normalize(weight, dim=1) * 0.1)
        return lm


@torch.no_grad()
def snapshots(lm, first_prompt):
    last = lm.model.layers[23].mlp.down_proj
    activation = []
    hook = last.register_forward_pre_hook(lambda _, args: activation.append(args[0][0, -1]))
    try:
        lm(input_ids=torch.tensor([first_prompt]), use_cache=False)
    finally:
        hook.remove()
    direction = activation[0]
    states = {"first": Reversal(lm, seed=3).export()}
    for name, chosen in (("ce", 20), ("dpo", 21)):
        adapter = Reversal(lm, seed=5)
        branch = adapter.branches["23"]
        branch.a[0].copy_(direction / direction.square().sum())
        branch.b[:, 0].copy_(1000 * lm.get_input_embeddings().weight[chosen])
        states[name] = adapter.export()
    common = fit._digest(states["first"])
    report = {
        k: {
            "start_sha256": common,
            "reference_sha256": common if k == "dpo" else None,
            "state_sha256": fit._digest(state),
            "order_sha256": "a" * 64,
        }
        for k, state in states.items()
    }
    return states, report


@torch.no_grad()
def uncached(model, row, cap):
    ids = torch.from_numpy(row[row >= 0])[None]
    result = np.full(cap, -1, dtype=np.int64)
    for i in range(cap):
        logits = model(input_ids=ids, use_cache=False).logits[0, -1]
        token = int(logits.argmax())
        result[i] = token
        if token in (2, 0):
            break
        ids = torch.cat((ids, torch.tensor([[token]])), 1)
    return result


def small():
    return {
        "prompts": np.array([[5, 6, 7], [6, 7, -1], [6, 5, 7], [8, 9, -1]], np.int64),
        "no_cue": np.array([[5, 7, -1], [9, 6, 7]], np.int64),
        "no_preference": np.array([[10, 6, 7], [9, 5, 7]], np.int64),
    }


class ReversalEvalTests(unittest.TestCase):
    def test_prompt_only_contract_rejects_labels_shapes_gaps_and_duplicates(self):
        dev = {}
        for name, n in (("prompts", 160), ("no_cue", 80), ("no_preference", 80)):
            ids = np.full((n, 256), -1, np.int64)
            ids[:, 0] = 248045
            ids[:, 1] = np.arange(n)
            dev[name] = ids
        ev.validate(dev)
        with self.assertRaises(ValueError):
            ev.validate(dev | {"replies": object()})
        with self.assertRaises(ValueError):
            ev.validate({"prompts": dev["prompts"]})
        x = dev["no_cue"]
        for bad in (x[:-1], x[:, :-1], x.astype(np.int32), np.ma.array(x), x[:1].repeat(80, 0)):
            with self.assertRaises(ValueError):
                ev.validate(dev | {"no_cue": bad})
        for index, token in ((0, -1), (1, -2), (1, 248320), (3, 4)):
            changed = x.copy()
            changed[0, index] = token
            with self.assertRaises(ValueError):
                ev.validate(dev | {"no_cue": changed})

    def test_prefill_once_per_row_first_stop_last_stop_and_cap(self):
        model = counter()
        ids = np.array([[1, 7, -1], [1, 6, 5], [3, 4, -1], [6, 8, -1]], np.int64)
        generated, meta = ev._decode(model, ids, stops=(8, 9), cap=3)
        self.assertEqual(generated.dtype, np.int64)
        np.testing.assert_array_equal(generated, [[8, -1, -1], [6, 7, 8], [5, 6, 7], [9, -1, -1]])
        self.assertEqual(
            model.model.calls,
            [
                ([1, 7], True), ([1, 6, 5], True), ([6], False), ([7], False),
                ([3, 4], True), ([5], False), ([6], False), ([6, 8], True),
            ],
        )
        self.assertEqual((meta["rows"], meta["tokens"], meta["capped"]), (4, 8, 1))
        self.assertEqual(meta["stops"], {"8": 2, "9": 1})
        self.assertGreaterEqual(meta["later_token_s"], 0)
        self.assertGreaterEqual(meta["elapsed_s"], meta["first_token_s"] * 4)
        _, one = ev._decode(model, ids[:1], stops=(8, 9), cap=1)
        self.assertIsNone(one["later_token_s"])
        self.assertEqual(one["capped"], 0)

    def test_terminal_at_position_192_and_identical_unstopped_trajectory(self):
        model = counter(196)
        prefix = np.array([[0]], dtype=np.int64)
        for stops, capped in (((192, 193), 0), ((193, 194), 1)):
            out, stats = ev._decode(model, prefix, stops=stops, cap=192)
            np.testing.assert_array_equal(out, np.arange(1, 193)[None])
            self.assertEqual(stats["tokens"], 192)
            self.assertEqual(stats["capped"], capped)
            self.assertEqual(sum(stats["stops"].values()), 1 - capped)

    def test_reject_output_holes_early_cuts_and_post_stop_tokens(self):
        for row in ([-1, -1], [3, -1], [8, 5], [8, 8], [3, -1, 8], [16], [-2]):
            with self.assertRaises(ValueError):
                ev._counts(np.array([row], dtype=np.int64), 16, (8, 9))

    def test_no_suppression_or_extra_tokens_on_ties_and_fail_closed_on_invalid_steps(self):
        ids = np.array([[9, 10]], np.int64)
        model = counter()
        model.get_output_embeddings().weight.zero_()
        out, _ = ev._decode(model, ids, stops=(0, 1), cap=3)
        np.testing.assert_array_equal(out, [[0, -1, -1]])
        model = counter()
        model.model.missing_cache = True
        with self.assertRaises(ValueError):
            ev._decode(model, ids, stops=(8, 9), cap=3)
        for value in (float("-inf"), float("nan")):
            model = counter()
            model.get_output_embeddings().weight[4, 11] = value
            with self.assertRaises(ValueError):
                ev._decode(model, ids, stops=(8, 9), cap=3)

    def test_tiny_qwen_cached_and_reloaded_branches_match_each_independent_prefix(self):
        lm = tiny()
        dev = {
            k: np.vstack((rows, np.where(rows < 0, -1, rows + 23)))
            for k, rows in small().items()
        }
        states, report = snapshots(lm, dev["prompts"][0].tolist())
        original = [(id(p), p._version) for p in lm.parameters()]
        with patch.object(fit, "reload", wraps=fit.reload) as loads:
            generated, stats = ev._evaluate(lm, states, report, dev, cap=3, stops=(2, 0))
        self.assertEqual(loads.call_count, 2)
        json.dumps(stats, allow_nan=False)
        self.assertEqual(set(generated), {"base", "ce", "dpo", "no_cue", "no_preference"})
        self.assertEqual(stats.keys(), generated.keys())
        self.assertEqual(generated["ce"][0, 0], 20)
        self.assertEqual(generated["dpo"][0, 0], 21)
        layers = fit.reload(lm, states, report)
        for name, output in generated.items():
            rows = dev[name] if name.startswith("no_") else dev["prompts"]
            branch = "ce" if name == "ce" else "dpo"
            model = lm if name == "base" else layers[branch].bind(lm)
            expected = np.stack([uncached(model, row, 3) for row in rows])
            np.testing.assert_array_equal(output, expected)
            replay = 2 if name.startswith("no_") else 4
            self.assertEqual(stats[name]["replay_rows"], replay)
            self.assertEqual(stats[name]["replay_tokens"], int((expected[:replay] >= 0).sum()))
        self.assertEqual(original, [(id(p), p._version) for p in lm.parameters()])

    def test_wrong_reload_or_divergent_ablation_replay_fails(self):
        lm, dev = tiny(), small()
        states, report = snapshots(lm, dev["prompts"][0].tolist())
        with self.assertRaises(ValueError):
            ev._evaluate(lm, states | {"ce": states["dpo"]}, report, dev, cap=1, stops=(2, 0))
        original = ev._decode
        seen = 0

        def altered(model, rows, **options):
            nonlocal seen
            out, meta = original(model, rows, **options)
            if np.array_equal(rows, dev["no_preference"]):
                seen += 1
                if seen == 2:
                    out[-1, 0] = (out[-1, 0] + 1) % 64
            return out, meta

        with patch.object(ev, "_decode", new=altered), self.assertRaisesRegex(ValueError, "replay"):
            ev._evaluate(lm, states, report, dev, cap=1, stops=(2, 0))
