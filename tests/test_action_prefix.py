import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from inkling_duplex import action_prefix as fast
from inkling_duplex.grounded import Grounded, WIDTH


extract = fast.extract
TYPES = ("linear_attention", "linear_attention", "linear_attention", "full_attention") * 6
TOKENS = (3, 7)


def prompts(*spans, width=192):
    n = len(spans)
    ids = np.full((n, width), -1, np.int64)
    prior = np.zeros_like(ids, dtype=bool)
    current = np.zeros_like(prior)
    for i, (length, last) in enumerate(spans):
        ids[i, :length] = (np.arange(length) + 11 * i) % 63 + 1
        prior[i, 1:3] = True
        current[i, last - 2:last] = True
    return {"ids": ids, "prior": prior, "current": current, "cue": np.arange(n, dtype=np.int64) % 3}


def reader(pooling="attention"):
    return Grounded(seed=296311, pooling=pooling).eval().requires_grad_(False)


class Delta(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.layer_idx = i
        self.shift = nn.Parameter(torch.tensor((i + 1) / 1024, dtype=torch.float16))

    def forward(self, states):
        return states + self.shift


class Attention(Delta):
    is_causal = True

    def forward(self, states):
        context = states[:, :, :1].float().cumsum(1) / 1024
        return super().forward(states) + context.half()


class Block(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.block_type = TYPES[i]
        if self.block_type == "linear_attention":
            self.linear_attn = Delta(i)
        else:
            self.self_attn = Attention(i)

    def forward(self, states):
        if self.block_type == "linear_attention":
            return self.linear_attn(states)
        return self.self_attn(states)


class Norm(nn.Module):
    def forward(self, states):
        return -states


class Rotary(nn.Module):
    rope_type = "default"


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=24, layer_types=list(TYPES), hidden_size=WIDTH,
            model_type="qwen3_5_text", vocab_size=64, tie_word_embeddings=True,
            _attn_implementation="sdpa", output_attentions=False, output_hidden_states=False,
            is_causal=True, return_dict=True,
        )
        weights = (torch.arange(64 * WIDTH).reshape(64, WIDTH) % 31 - 15).half() / 32
        self.embed_tokens = nn.Embedding.from_pretrained(weights)
        self.rotary_emb = Rotary()
        self.layers = nn.ModuleList(Block(i) for i in range(24))
        self.norm = Norm()
        self.calls = []

    def forward(self, *, inputs_embeds, use_cache, cache=None):
        if use_cache is not False or cache is not None or torch.is_grad_enabled():
            raise AssertionError("Expected a stateless frozen call")
        self.calls.append(tuple(inputs_embeds.shape[:2]))
        states = inputs_embeds
        for layer in self.layers[:self.config.num_hidden_layers]:
            states = layer(states)
        return SimpleNamespace(last_hidden_state=self.norm(states), cache=None)


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Body()
        self.config = self.model.config
        self.lm_head = nn.Linear(WIDTH, 64, bias=False, dtype=torch.float16)
        self.lm_head.weight = self.model.embed_tokens.weight
        self.eval().requires_grad_(False)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head


FAKE = SimpleNamespace(
    Qwen3_5ForCausalLM=LM, Qwen3_5TextModel=Body, Qwen3_5DecoderLayer=Block,
    Qwen3_5GatedDeltaNet=Delta, Qwen3_5Attention=Attention, Qwen3_5RMSNorm=Norm,
    Qwen3_5TextRotaryEmbedding=Rotary,
)


def stamp(module):
    return [(name, id(p), p.data_ptr(), p._version, p.requires_grad, p.grad is None)
            for name, p in module.named_parameters()]


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(fast, "_qwen", return_value=FAKE))
        self.lm = LM()
        self.reader = reader()
        self.table = prompts((19, 13), (7, 7), (9, 7), (14, 11), width=20)

    def bind(self, **kwargs):
        return fast.ActionPrefix(self.lm, self.reader, **kwargs)

    def test_trim_reuses_the_original_readout_with_every_user_state_in_row_order(self):
        expected, _ = extract.collect(self.lm, self.table, TOKENS)
        prefix = self.bind()
        features = prefix.features(self.table)
        self.assertEqual(set(features), set(expected))
        for key in ("cue", "prior", "current", "lengths"):
            self.assertTrue(torch.equal(features[key], expected[key]))
        selected = features["prior"] | features["current"]
        self.assertTrue(torch.equal(features["hidden"][selected], expected["hidden"][selected]))
        for i, end in enumerate((13, 7, 7, 11)):
            self.assertTrue(torch.equal(features["hidden"][i, :end], expected["hidden"][i, :end]))
            self.assertFalse(features["hidden"][i, end:].count_nonzero())
        self.assertTrue(torch.equal(prefix(self.table), self.reader(**expected)))
        self.assertFalse(features["hidden"].requires_grad)
        self.assertEqual(prefix(self.table).dtype, torch.float32)

    def test_one_forward_per_group_no_suffix_final_norm_vocabulary_or_replay(self):
        prefix = self.bind()
        self.assertEqual(len(prefix._body.layers), extract.TAP)
        self.assertIsInstance(prefix._body.norm, nn.Identity)
        with (
            patch.object(Norm, "forward", side_effect=AssertionError),
            patch.object(nn.functional, "linear", side_effect=AssertionError),
            patch.object(nn.Module, "register_forward_hook", side_effect=AssertionError),
        ):
            prefix.features(self.table)
        self.assertEqual(prefix._body.calls, [(2, 7), (1, 11), (1, 13)])
        self.assertFalse(self.lm.model.calls)

    def test_batch_boundaries_and_full_prompt_control(self):
        full = self.bind(trim_suffix=False)
        table = prompts(*[(12, 8)] * 17, width=12)
        features = full.features(table)
        self.assertEqual(full._body.calls, [(16, 12), (1, 12)])
        expected, _ = extract.collect(self.lm, table, TOKENS)
        self.assertTrue(torch.equal(features["hidden"], expected["hidden"]))
        self.assertTrue(torch.equal(full(table), self.bind()(table)))

    def test_matched_reference_runs_the_pinned_projection_and_policy_once_per_request(self):
        row = prompts((41, 32))
        oracle, _ = extract.collect(self.lm, row, TOKENS)
        expected = self.reader(**oracle)
        self.lm.model.calls.clear()
        reference = fast.ActionReference(self.lm, self.reader, TOKENS)
        candidate = self.bind()
        with patch.object(extract, "_forward", wraps=extract._forward) as full:
            scores = reference(row)
            self.assertTrue(torch.equal(expected, scores))
            self.assertTrue(torch.equal(scores, candidate(row)))
            self.assertEqual(full.call_count, 1)
        self.assertEqual(self.lm.model.calls, [(1, 41)])
        self.assertEqual(candidate._body.calls, [(1, 32)])
        self.assertFalse(self.lm.model.layers[19]._forward_hooks)

    def test_reference_rejects_invalid_action_tokens_and_nonfinite_margins(self):
        for action in ((1,), (1, 1), (1, 64), (False, 1), (-1, 1), (3, 7, 9)):
            with self.subTest(action=action), self.assertRaises(ValueError):
                fast.ActionReference(self.lm, self.reader, action)
        reference = fast.ActionReference(self.lm, self.reader, TOKENS)
        with patch.object(extract, "_forward", return_value=(torch.tensor([torch.nan]), None)):
            with self.assertRaisesRegex(ValueError, "margin"):
                reference(prompts((14, 10)))

    def test_suffix_changes_are_inert_but_context_before_and_between_spans_is_preserved(self):
        prefix = self.bind()
        table = prompts((40, 32))
        original = prefix.features(table)["hidden"]
        table["ids"][0, 32:40] = 63
        self.assertTrue(torch.equal(prefix.features(table)["hidden"], original))
        for k in (0, 12):
            with self.subTest(position=k):
                table["ids"][0, k] = 61
                got = prefix.features(table)["hidden"]
                self.assertFalse(torch.equal(original[:, 31], got[:, 31]))
                expected, _ = extract.collect(self.lm, table, TOKENS)
                self.assertTrue(torch.equal(got[:, 31], expected["hidden"][:, 31]))
                table["ids"][0, k] = k + 1

    def test_frozen_parameters_shared_and_module_state_private(self):
        before = stamp(self.lm), stamp(self.reader)
        prefix = self.bind()
        self.assertIsNot(prefix._body.config, self.lm.model.config)
        self.assertIsNot(prefix._body.layers[19], self.lm.model.layers[19])
        self.assertIsNot(prefix._reader, self.reader)
        for copied, original in ((prefix._body, self.lm.model), (prefix._reader, self.reader)):
            parameters = dict(original.named_parameters())
            for name, parameter in copied.named_parameters():
                self.assertIs(parameter, parameters[name])
        prefix(self.table)
        self.assertEqual(before, (stamp(self.lm), stamp(self.reader)))
        self.assertEqual(len(self.lm.model.layers), 24)
        self.assertIsInstance(self.lm.model.norm, Norm)

    def test_base_callbacks_added_after_binding_are_isolated_in_both_directions(self):
        prefix = self.bind()
        seen = []
        copied = []
        self.addCleanup(
            prefix._body.layers[19].register_forward_hook(
                lambda m, args, output: copied.append(id(m))
            ).remove
        )
        modules = [self.lm.model, self.lm.model.layers[19], self.lm.model.embed_tokens, self.reader]
        for module in modules:
            handle = module.register_forward_hook(lambda m, args, output: seen.append(id(m)))
            self.addCleanup(handle.remove)
        expected = prefix(self.table)
        self.assertEqual(seen, [])
        reference, _ = extract.collect(self.lm, self.table, TOKENS)
        self.assertTrue(torch.equal(expected, self.reader(**reference)))
        self.assertEqual(set(seen), {id(m) for m in modules})
        self.assertEqual(copied, [id(prefix._body.layers[19])] * 3)
        self.assertTrue(all(len(m._forward_hooks) == 1 for m in modules))

    def test_preexisting_interventions_rejected_and_not_removed(self):
        for target in (self.lm.model, self.lm.model.layers[19], self.reader):
            with self.subTest(target=type(target).__name__):
                with target.register_forward_pre_hook(lambda *args: None):
                    with self.assertRaises(ValueError):
                        self.bind()
                    self.assertEqual(len(target._forward_pre_hooks), 1)

    def test_failure_propagates_without_corrupting_following_requests(self):
        prefix = self.bind()
        before = prefix(self.table)
        with patch.object(prefix._body.layers[0], "forward", side_effect=RuntimeError("device")):
            with self.assertRaisesRegex(RuntimeError, "device"):
                prefix(self.table)
        self.assertTrue(torch.equal(before, prefix(self.table)))
        self.assertFalse(self.lm.model.layers[19]._forward_hooks)

    def test_malformed_state_or_cache_return_is_never_used(self):
        prefix = self.bind()
        for shape, dtype, fill, cache in (
            ((2, 7, WIDTH), torch.float16, 0, object()),
            ((2, 6, WIDTH), torch.float16, 0, None),
            ((2, 7, WIDTH), torch.float32, 0, None),
            ((2, 7, WIDTH), torch.float16, float("inf"), None),
        ):
            bad = SimpleNamespace(last_hidden_state=torch.full(shape, fill, dtype=dtype), cache=cache)
            with patch.object(prefix._body, "forward", return_value=bad), self.assertRaises(ValueError):
                prefix(self.table)

    def test_reject_invalid_blind_spans_even_in_the_dropped_suffix(self):
        prefix = self.bind()
        for field, where, value in (
            ("prior", 0, False), ("prior", (0, 7), True),
            ("current", (0, 2), True), ("current", (1, 7), True),
            ("ids", (0, 14), -1), ("ids", (0, 18), 64), ("ids", (0, 19), -2),
            ("cue", 0, 3), ("cue", 2, -1),
        ):
            table = {k: v.copy() for k, v in self.table.items()}
            table[field][where] = value
            with self.subTest(field=field, where=where), self.assertRaises(ValueError):
                prefix(table)
        for malformed in (
            self.table | {"target": np.zeros(4, bool)}, self.table | {"cue": np.zeros(4, bool)},
            self.table | {"prior": self.table["current"], "current": self.table["prior"]},
            self.table | {"current": np.zeros((4, 20), bool)}, prompts((193, 5), width=193),
        ):
            with self.assertRaises(ValueError):
                prefix(malformed)
        self.assertFalse(prefix._body.calls)

    def test_fail_closed_on_incompatible_or_mutable_networks(self):
        body = self.lm.model
        for target, field, bad in (
            (body.config, "num_hidden_layers", 20),
            (body.config, "layer_types", list(reversed(TYPES))),
            (body.config, "_attn_implementation", "eager"),
            (body.config, "is_causal", False),
            (body.config, "tie_word_embeddings", False),
            (body.config, "output_hidden_states", True),
            (body.config, "output_hidden_states", 0),
            (body.config, "output_hidden_states", []),
            (body.config, "return_dict", False),
            (body.rotary_emb, "rope_type", "dynamic"),
            (body.layers[3].self_attn, "is_causal", False),
            (body.layers[19].self_attn, "layer_idx", 18),
            (body.layers[0], "block_type", "full_attention"),
            (body.layers[0], "training", True),
            (self.lm, "training", True),
            (self.reader, "training", True),
        ):
            with self.subTest(field=field), patch.object(target, field, bad), self.assertRaises(ValueError):
                self.bind()
        with self.assertRaises(ValueError):
            fast.ActionPrefix(nn.Identity(), self.reader)
        with self.assertRaises(ValueError):
            fast.ActionPrefix(self.lm, nn.Identity())
        with self.assertRaises(ValueError):
            self.bind(trim_suffix=1)
        with patch.object(self.lm, "lm_head", nn.Linear(WIDTH, 64, bias=False).half().eval().requires_grad_(False)):
            with self.assertRaises(ValueError):
                self.bind()
        for parameter in (self.reader.bias, body.layers[2].linear_attn.shift):
            parameter.requires_grad_(True)
            with self.assertRaises(ValueError):
                self.bind()
            parameter.requires_grad_(False)

    def test_shared_weight_change_after_binding_is_not_silently_accepted(self):
        prefix = self.bind()
        self.reader.bias.add_(0.25)
        with self.assertRaises(ValueError):
            prefix(self.table)
        self.assertFalse(prefix._body.calls)


@unittest.skipUnless(os.environ.get("RUN_ACTION_PREFIX_QWEN") == "1", "Opt-in Transformers test")
class NativePrefixTests(unittest.TestCase):
    def test_mixed_qwen_matches_full_prompt_tap_and_reader_across_chunk_boundaries(self):
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(641)
            config = Qwen3_5TextConfig(
                vocab_size=64, hidden_size=WIDTH, intermediate_size=16, num_hidden_layers=24,
                num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                linear_num_key_heads=1, linear_num_value_heads=2,
                linear_key_head_dim=16, linear_value_head_dim=16,
                layer_types=list(TYPES), max_position_embeddings=256,
                pad_token_id=0, eos_token_id=2, tie_word_embeddings=True,
                attn_implementation="sdpa",
            )
            model = Qwen3_5ForCausalLM(config).half().eval().requires_grad_(False)
        policy = reader()
        before = stamp(model)
        baseline = fast.ActionReference(model, policy, TOKENS)
        prefix = fast.ActionPrefix(model, policy)
        control = fast.ActionPrefix(model, policy, trim_suffix=False)
        for length, end in ((7, 5), (65, 63), (129, 127), (192, 192)):
            with self.subTest(length=length, end=end):
                row = prompts((length, end))
                reference, _ = extract.collect(model, row, TOKENS)
                expected = reference["hidden"]
                self.assertTrue(torch.equal(control.features(row)["hidden"], expected))
                features = prefix.features(row)
                actual = features["hidden"]
                mask = reference["prior"] | reference["current"]
                torch.testing.assert_close(actual[mask], expected[mask], rtol=0.002, atol=0.003)
                torch.testing.assert_close(actual[:, end - 1], expected[:, end - 1], rtol=0.002, atol=0.003)
                observed = expected[mask].float()
                error = torch.linalg.vector_norm(actual[mask].float() - observed)
                self.assertLessEqual(error.item(), 0.002 * torch.linalg.vector_norm(observed).item())
                result = prefix(row)
                target = policy(**reference)
                self.assertTrue(torch.equal(baseline(row), target))
                self.assertTrue(torch.equal(result, policy(**features)))
                torch.testing.assert_close(result, target, rtol=0, atol=0.001)
                self.assertTrue(torch.equal(result > 0, target > 0))
                self.assertFalse(model.model.layers[19]._forward_hooks)
        self.assertEqual(before, stamp(model))
