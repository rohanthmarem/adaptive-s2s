import unittest
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts import v6_cue_prefill as cue
from scripts import v6_cue_prefill_t4 as experiment


def empty_cache(config):
    layers = []
    for kind in config.layer_types:
        if kind == experiment.FULL:
            layer = SimpleNamespace(is_initialized=False, keys=None, values=None)
        else:
            layer = SimpleNamespace(
                has_previous_state={0: False}, is_conv_states_initialized={0: False},
                is_recurrent_states_initialized={0: False}, conv_kernel_size={0: None},
                record_past=False, cumulative_length_linear=torch.zeros((), dtype=torch.int64),
                conv_states={0: None}, recurrent_states={0: None},
            )
        layers.append(layer)
    return SimpleNamespace(layers=layers, offloading=False)


def causal(*, position_ids, **kwargs):
    return position_ids + 2


def recurrent(*, position_ids, **kwargs):
    return position_ids + 4


class Layer(torch.nn.Module):
    def __init__(self, i, code):
        super().__init__()
        self.i = i
        self.block_type = experiment.TYPES[i]
        self.code = code

    def forward(self, h, *, cache, attention_mask, position_ids, position_embeddings, use_cache):
        layer = cache.layers[self.i]
        n = h.shape[1]
        full = self.block_type == experiment.FULL
        offset = 0
        if full and layer.is_initialized:
            offset = layer.keys.shape[2]
        if not full:
            offset = int(layer.cumulative_length_linear)
        expected = torch.arange(offset, offset + n)[None]
        if (
            not use_cache or not torch.equal(position_ids, expected)
            or not torch.equal(attention_mask, expected + (2 if full else 4))
            or not torch.equal(position_embeddings[0], expected + 3)
            or not torch.equal(position_embeddings[1], expected + 5)
        ):
            raise ValueError("Shifted or discarded native mask or position")
        if self.i in (19, 23):
            h = h + self.code
        if full:
            values = h[:, None]
            layer.keys = values.clone() if not offset else torch.cat((layer.keys, values), dim=2)
            layer.values = layer.keys + 1
            layer.is_initialized = True
        else:
            layer.conv_states[0] = h[:, -1:, :].repeat(1, 2, 1)
            layer.recurrent_states[0] = h[:, None, -1:, :].float()
            layer.has_previous_state[0] = True
            layer.is_conv_states_initialized[0] = True
            layer.is_recurrent_states_initialized[0] = True
            layer.conv_kernel_size[0] = 2
            layer.cumulative_length_linear.add_(n)
        return h + 1


class Body:
    def __init__(self, code):
        self.config = SimpleNamespace(layer_types=experiment.TYPES)
        self.layers = [Layer(i, code) for i in range(24)]

    def embed_tokens(self, ids):
        return (ids[:, :, None] % 17).repeat(1, 1, 2).half()

    def rotary_emb(self, hidden, positions):
        if positions.shape != (3, 1, hidden.shape[1]):
            raise ValueError("Unexpected rotary geometry")
        return positions[0] + 3, positions[0] + 5

    def norm(self, hidden):
        return hidden - 1

    def __call__(self, *, input_ids, cache, use_cache):
        h = self.embed_tokens(input_ids)
        if cache is None:
            cache = empty_cache(self.config)
            offset = 0
        else:
            offset = cache.layers[3].keys.shape[2]
        positions = torch.arange(offset, offset + h.shape[1])[None]
        rotary = self.rotary_emb(h, positions[None].expand(3, 1, -1))
        for i, layer in enumerate(self.layers):
            mask = positions + (2 if i % 4 == 3 else 4)
            h = layer(
                h, cache=cache, use_cache=use_cache, position_ids=positions,
                position_embeddings=rotary, attention_mask=mask,
            )
        return SimpleNamespace(last_hidden_state=self.norm(h), cache=cache)


class SyntheticDecoder(experiment.Decoder):
    def __init__(self):
        self.lm = SimpleNamespace(model=Body(0))
        self.device = torch.device("cpu")
        self.qwen = SimpleNamespace(
            DynamicCache=empty_cache, create_causal_mask=causal, create_recurrent_attention_mask=recurrent,
        )
        self.deadline = perf_counter_ns() + 60 * 10**9
        self.bound = []

    def sync(self):
        self.check()

    def _bound(self, code):
        self.bound.append(code)
        return Body(code)

    def _choose(self, hidden):
        logits = hidden[:, -1].clone()
        choice = int(logits[0, 0]) if hidden.shape[1] > 1 else cue.STOPS[0]
        return choice, logits, torch.tensor([[choice]])


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(
            experiment.native, WIDTH=2, KV=(1, 2), CONV=(1, 2, 2), RECURRENT=(1, 1, 1, 2),
        ))
        self.decoder = SyntheticDecoder()
        self.ids = (248045, 1, 2, 8, 248046, 14)

    def test_audit_and_resume_equal_native_for_all_codes(self):
        boundary, outputs = set(), set()
        for code in cue.CUES:
            oracle = self.decoder.oracle(self.ids, code)
            fresh, ready, zero = [
                experiment._trial(self.decoder, self.ids, code, arm, 192) for arm in "ABC"
            ]
            self.assertTrue(cue._same(fresh, ready))
            self.assertTrue(cue._same(fresh, zero))
            self.assertEqual(oracle["lower"], ready["lower"])
            self.assertEqual(oracle["first_logits"], ready["first_logits"])
            self.assertEqual(fresh["state_length"], len(self.ids) + 1)
            self.assertEqual(len(fresh["ids"]), 2)
            boundary.add(oracle["lower"])
            outputs.add(oracle["first"])
        self.assertEqual(len(boundary), 1)
        self.assertEqual(len(outputs), 4)

    def test_every_lower_tensor_kind_is_guarded_before_commit(self):
        for mutate in (
            lambda b: b.hidden.add_(1), lambda b: b.positions.add_(1),
            lambda b: b.masks[experiment.LINEAR].add_(1),
            lambda b: b.masks[experiment.FULL].add_(1), lambda b: b.rotary[1].add_(1),
            lambda b: b.cache.layers[3].keys.add_(1), lambda b: b.cache.layers[15].values.add_(1),
            lambda b: b.cache.layers[18].conv_states[0].add_(1),
            lambda b: b.cache.layers[0].recurrent_states[0].add_(1),
            lambda b: b.cache.layers[14].cumulative_length_linear.add_(1),
            lambda b: b.cache.layers[20].cumulative_length_linear.add_(1),
            lambda b: setattr(b.cache.layers[19], "is_initialized", True),
        ):
            with self.subTest(mutation=mutate):
                state = self.decoder.prepare(self.ids, lambda: True)
                mutate(state.body)
                with self.assertRaises(ValueError):
                    self.decoder.decode(self.ids, 2, state, 1, lambda: True)

    def test_no_cue_binding_before_final_and_no_cross_decoder_transfer(self):
        state = self.decoder.prepare(self.ids, lambda: True)
        self.assertFalse(self.decoder.bound)
        for decoder, ids in ((SyntheticDecoder(), self.ids), (self.decoder, self.ids[:-1])):
            with self.assertRaisesRegex(ValueError, "Changed decoder"):
                decoder.decode(ids, 1, state, 1, lambda: True)

    def test_all_edit_controls_fresh_and_cancel_skips_decode(self):
        for reason in cue.REFUSALS:
            trial = experiment._trial(
                self.decoder, self.ids, 0, "B", 192, refusal=reason, other=self.ids[:-2],
            )
            self.assertEqual((trial["route"], trial["lower"]), ("fresh", None))
            self.assertGreater(trial["prep_ns"], 0)
        count = len(self.decoder.bound)
        cancel = experiment._cancel(self.decoder, self.ids)
        self.assertEqual(cancel["emitted"], 0)
        self.assertEqual(len(self.decoder.bound), count)

    def test_cancel_between_upper_blocks_never_calls_head(self):
        state = self.decoder.prepare(self.ids, lambda: True)
        with patch.object(self.decoder, "_choose", side_effect=AssertionError("early emission")):
            self.assertIsNone(self.decoder.decode(
                self.ids, 1, state, 192, lambda: not state.body.cache.layers[19].is_initialized,
            ))
        self.assertFalse(state.body.cache.layers[23].is_initialized)

    def test_complete_deterministic_synthetic_schedule(self):
        from test_v6_cue_prefill import packet

        receipt = experiment.measure(self.decoder, packet(), perf_counter_ns())
        summary = cue.check(receipt, packet())
        self.assertEqual(set(summary["exact"].values()), {12})
        self.assertEqual(summary["revisions"]["fresh_exact"], 4)
        self.assertEqual(summary["generated"], {"A": 24, "B": 24})
