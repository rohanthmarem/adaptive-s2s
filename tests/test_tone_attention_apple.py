import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from inkling_duplex import tone_attention_apple as apple


TINY = apple.Layout(width=8, value=4, attention=8, vocab=13)
PROMPT = [3, 2, 7]
DECODE = [6, 5]


def weights(shape, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(-4, 5, size=shape).astype(np.float32) / 16


def state():
    result = {}
    for i in (19, 23):
        for index, (name, size) in enumerate((("v_proj", 4), ("o_proj", 8))):
            key = f"projections.{i}_{name}."
            result[key + "A"] = weights((4, 8), 90 * i + index)
            result[key + "B"] = weights((size, 4), 80 * i + index)
            result[key + "G"] = weights((4, 4), 70 * i + index) * 4
    return result


class ArrayCore:
    float16 = np.float16
    float32 = np.float32
    int32 = np.int32
    array = staticmethod(np.array)
    concatenate = staticmethod(np.concatenate)
    cumsum = staticmethod(np.cumsum)
    mean = staticmethod(np.mean)
    ones = staticmethod(np.ones)
    isfinite = staticmethod(np.isfinite)
    all = staticmethod(np.all)
    argmax = staticmethod(np.argmax)
    compile = staticmethod(lambda function: function)
    eval = staticmethod(lambda *args: None)


class ArrayModule:
    training = False


class ArrayLinear(ArrayModule):
    def __init__(self, dim, size, bias):
        self.weight = np.zeros((size, dim), dtype=np.float16)

    def __call__(self, values):
        return values @ self.weight.T


class Decoder:
    def __init__(self, backbone):
        self.backbone = backbone
        self.caches = []
        self.text = SimpleNamespace(
            args=SimpleNamespace(tie_word_embeddings=True, hidden_size=8, vocab_size=13),
            model=backbone,
            training=False,
            make_cache=self.make_cache,
        )

    def make_cache(self):
        cache = [dict(offset=0) for _ in range(24)]
        self.caches.append(cache)
        return cache

    def advance(self, ids, cache, embeddings=None):
        table = self.backbone.embed_tokens.weight
        hidden = table[ids] if embeddings is None else embeddings
        for i in (19, 23):
            hidden = hidden + self.backbone.layers[i].self_attn(hidden, cache[i])
        return hidden[:, -1] @ table.T


def decoder(mx=ArrayCore, module=ArrayModule, linear=ArrayLinear):
    class Attention(module):
        def __init__(self, index):
            super().__init__()
            self.v_proj = linear(8, 4, bias=False)
            self.o_proj = linear(8, 8, bias=False)
            self.v_proj.weight = mx.array(weights((4, 8), index), dtype=mx.float16)
            self.o_proj.weight = mx.array(weights((8, 8), index + 1), dtype=mx.float16)

        def __call__(self, hidden, cache):
            offset = cache["offset"]
            value = self.v_proj(hidden)
            if offset:
                value = mx.concatenate((cache["values"], value), axis=1)
            cache.update(values=value, offset=value.shape[1])
            context = mx.cumsum(value.astype(mx.float32), axis=1)[:, offset:]
            mixed = mx.concatenate((context, context), axis=2).astype(mx.float16) * hidden
            return self.o_proj(mixed)

    backbone = module()
    backbone.embed_tokens = module()
    backbone.embed_tokens.weight = mx.array(weights((13, 8), 4), dtype=mx.float16)
    backbone.layers = [module() for _ in range(24)]
    for i in (19, 23):
        backbone.layers[i].is_linear = False
        backbone.layers[i].self_attn = Attention(i)
    if hasattr(backbone, "eval"):
        backbone.eval()
        backbone.freeze()
    return Decoder(backbone)


def torch_reference(params, mode, code):
    import torch
    from torch.nn.functional import linear

    def project(i, name, x, base):
        y = linear(x, torch.from_numpy(base).half())
        if mode == "disabled" or code is None:
            return y
        prefix = f"projections.{i}_{name}."
        a, b, g = (torch.tensor(params[prefix + key]) for key in ("A", "B", "G"))
        mask = torch.ones(x.shape[1], 1)
        if mode == "shared":
            mask.zero_()
        elif mode == "final_only":
            mask[: len(PROMPT) - 1] = 0
        gain = 1 + mask * (g[code] - g.mean(0))
        return (y.float() + linear(linear(x.float(), a) * gain, b)).half()

    table = torch.from_numpy(weights((13, 8), 4)).half()
    h = table[[*PROMPT, *DECODE]].unsqueeze(0)
    values = {}
    for i in (19, 23):
        v = project(i, "v_proj", h, weights((4, 8), i))
        values[i] = v.numpy()
        context = v.float().cumsum(1).half().repeat(1, 1, 2)
        h = h + project(i, "o_proj", context * h, weights((8, 8), i + 1))
    return linear(h[:, len(PROMPT) - 1 :], table).numpy(), values


def parity(test, mx, model):
    params = state()
    for mode in ("context", "final_only", "shared", "disabled"):
        generator = apple.AttentionGenerator(model, params, mode=mode, layout=TINY)
        for code in range(4):
            with test.subTest(mode=mode, code=code), generator.lease(code) as lease:
                expected, values = torch_reference(params, mode, code)
                rows = []
                for tokens in (PROMPT, *([token] for token in DECODE)):
                    logits = lease.advance(mx.array([tokens], dtype=mx.int32))
                    rows.append(np.asarray(logits))
                actual = np.stack(rows, axis=1)
                test.assertEqual(actual.dtype, np.float16)
                np.testing.assert_allclose(actual, expected, rtol=0.002, atol=0.00025)
                cache = model.caches[-1]
                for i in (19, 23):
                    test.assertEqual(cache[i]["offset"], len(PROMPT) + len(DECODE))
                    np.testing.assert_allclose(
                        np.asarray(cache[i]["values"]), values[i], rtol=0.002, atol=0.00025
                    )
            test.assertFalse(model.caches[-1])


class PrecisionTests(unittest.TestCase):
    def test_missing_or_late_setting_and_prior_import_are_rejected(self):
        for launch, actual in ((None, "0"), ("1", "0"), ("0", "1")):
            with patch.object(apple, "_INITIAL_PRECISION", launch):
                with patch.dict(os.environ, MLX_ENABLE_TF32=actual):
                    with self.assertRaises(RuntimeError):
                        apple.require_precision()
                    self.assertEqual(os.environ["MLX_ENABLE_TF32"], actual)
        with patch.dict(sys.modules, {"mlx.core": object()}):
            with self.assertRaisesRegex(RuntimeError, "before importing"):
                apple._runtime.__wrapped__()


class AppleAttentionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(apple, "_runtime", return_value=(ArrayCore, ArrayLinear)))
        runtime = SimpleNamespace(modules={"mlx.core": ArrayCore})
        self.enterContext(patch.object(apple, "sys", runtime))
        self.enterContext(patch.object(apple, "_INITIAL_PRECISION", "0"))
        self.enterContext(patch.dict(os.environ, MLX_ENABLE_TF32="0"))
        self.model = decoder()
        self.ids = np.array([PROMPT], dtype=np.int32)

    def generator(self, mode="context", **kwargs):
        return apple.AttentionGenerator(self.model, state(), mode=mode, layout=TINY, **kwargs)

    def test_full_sequence_torch_reference_for_incremental_decoding(self):
        parity(self, ArrayCore, self.model)

    def test_snapshot_is_private_and_read_only_inputs_are_supported(self):
        params = state()
        for tensor in params.values():
            tensor.setflags(write=False)
        generator = apple.AttentionGenerator(self.model, params, layout=TINY)
        for tensor in params.values():
            self.assertFalse(tensor.flags.writeable)
            tensor.setflags(write=True)
            tensor.fill(0)
        with generator.lease(3) as actual, self.generator().lease(3) as reference:
            np.testing.assert_array_equal(actual.advance(self.ids), reference.advance(self.ids))

    def test_strict_weights_layout_and_code(self):
        key = "projections.19_v_proj.A"
        for bad in (np.zeros((4, 8)), np.ones((8, 4), "f"), np.full((4, 8), np.nan, "f")):
            with self.assertRaises(ValueError):
                apple.AttentionGenerator(self.model, state() | {key: bad}, layout=TINY)
        missing = state()
        del missing[key]
        for bad in (None, missing, state() | {"extra": np.zeros(1)}):
            with self.assertRaises(ValueError):
                apple.AttentionGenerator(self.model, bad, layout=TINY)
        with self.assertRaises(ValueError):
            self.generator("shuffled")
        generator = self.generator()
        for bad in (-1, 4, 1.0, True, [1, 0, 0, 0], np.array([0])):
            with self.assertRaises(ValueError):
                generator.lease(bad)
        self.model.backbone.layers[23].is_linear = True
        with self.assertRaises(ValueError):
            self.generator()

    def test_disabled_and_none_leave_native_logits_and_values_bit_exact(self):
        cache = self.model.make_cache()
        native = self.model.advance(self.ids, cache)
        disabled = apple.AttentionGenerator(self.model, mode="disabled", layout=TINY)
        for generator, tone in ((disabled, 3), (self.generator(), None)):
            with generator.lease(tone) as lease:
                self.assertIs(lease._decoder, self.model)
                np.testing.assert_array_equal(lease.advance(self.ids), native)
                for i in (19, 23):
                    np.testing.assert_array_equal(
                        self.model.caches[-1][i]["values"], cache[i]["values"]
                    )

    def test_interleaved_streams_preserve_native_projections_and_earlier_prompt(self):
        original = self.model.backbone.layers[19].self_attn.v_proj
        generator = self.generator()
        with generator.lease(0) as a, generator.lease(3) as b:
            a.advance(self.ids)
            b.advance(self.ids)
            va, vb = (cache[19]["values"] for cache in self.model.caches)
            self.assertFalse(np.array_equal(va, vb))
            self.assertIs(original, self.model.backbone.layers[19].self_attn.v_proj)
            with self.generator("shared").lease(0) as shared:
                shared.advance(self.ids)
                vs = self.model.caches[-1][19]["values"]
            with self.generator("final_only").lease(3) as final:
                final.advance(self.ids)
                vf = self.model.caches[-1][19]["values"]
            np.testing.assert_array_equal(vf[:, :-1], vs[:, :-1])
            np.testing.assert_array_equal(vf[:, -1], vb[:, -1])
            token = np.array([[6]], dtype=np.int32)
            xa, xb = a.advance(token), b.advance(token)
            with generator.lease(0) as fresh:
                fresh.advance(self.ids)
                np.testing.assert_array_equal(xa, fresh.advance(token))
            self.assertFalse(np.array_equal(xa, xb))
            with self.assertRaises(ValueError):
                a.advance(self.ids)
            self.assertFalse(self.model.caches[0])
            self.assertTrue(self.model.caches[1])
        self.assertTrue(all(not cache for cache in self.model.caches))

    def test_token_events_finish_and_close_on_lease_expiry(self):
        generator = self.generator()
        with generator.stream(PROMPT, 1, {12}, 2) as stream:
            events = list(stream)
            self.assertTrue(stream.closed)
            self.assertIn(events[-1].finish_reason, ("length", "stop"))
            self.assertFalse(self.model.caches[-1])
        with generator.stream(PROMPT, 1, {events[0].token_id}, 3) as stream:
            self.assertEqual(next(stream).finish_reason, "stop")
            self.assertTrue(stream.closed)
        stream = generator.stream(PROMPT, 2, {12}, 3)
        generator.invalidate()
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            next(stream)
        self.assertTrue(stream.closed)
        self.assertFalse(self.model.caches[-1])
        with generator.lease(np.int32(0)) as lease:
            lease.advance(self.ids)
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            lease.advance(self.ids)

    def test_changing_a_stream_cue_or_cache_terminates_the_lease(self):
        for change_cue in (False, True):
            with self.generator().lease(2) as lease:
                lease.advance(self.ids)
                initial = self.model.caches[-1]
                cache = initial if change_cue else self.model.make_cache()
                with self.assertRaisesRegex(RuntimeError, "Changed cue or cache"):
                    lease._decision([6], cache, 1 if change_cue else None)
                self.assertFalse(initial)
                with self.assertRaisesRegex(RuntimeError, "Stale"):
                    lease.advance(self.ids[:, -1:])

    def test_nonfinite_logits_never_emit_a_token(self):
        generator = self.generator("disabled")
        stream = generator.stream(PROMPT, None, {12}, 2)
        with patch.object(Decoder, "advance", return_value=np.full((1, 13), np.nan)):
            with self.assertRaises(FloatingPointError):
                next(stream)
        self.assertTrue(stream.closed)
        self.assertFalse(self.model.caches[-1])

    def test_revocation_within_projection_or_during_evaluation_discards_cache(self):
        valid = True
        generator = self.generator(current=lambda: valid)
        base = ArrayLinear.__call__

        def revoke(layer, hidden):
            nonlocal valid
            valid = False
            return base(layer, hidden)

        with patch.object(ArrayLinear, "__call__", revoke):
            with self.assertRaisesRegex(RuntimeError, "Stale"):
                next(generator.stream(PROMPT, 1, {12}, 2))
        self.assertFalse(self.model.caches[-1])
        valid = True
        with patch.object(ArrayCore, "eval", side_effect=lambda *_: generator.invalidate()):
            with self.assertRaisesRegex(RuntimeError, "Stale"):
                next(generator.stream(PROMPT, 1, {12}, 2))
        self.assertFalse(self.model.caches[-1])

    def test_fp32_cancellation_and_prefill_embeddings(self):
        values = state()
        key = "projections.19_v_proj."
        original = self.model.backbone.layers[19].self_attn.v_proj.weight
        original.fill(0)
        original[0, 0] = 1
        for suffix in ("A", "B", "G"):
            values[key + suffix].fill(0)
        values[key + "A"][0, 0] = 1
        values[key + "B"][0, 0] = 2**-13 - 1
        generator = apple.AttentionGenerator(self.model, values, layout=TINY)
        embeddings = np.ones((1, len(PROMPT), 8), dtype=np.float16)
        with generator.lease(0) as lease:
            lease.advance(self.ids, embeddings)
            value = self.model.caches[-1][19]["values"]
            self.assertEqual(value[0, -1, 0], 2**-13)
            with self.assertRaises(ValueError):
                lease.advance(self.ids[:, -1:], embeddings[:, -1:])

    def test_skipped_projection_and_out_of_turn_activation_fail_closed(self):
        generator = self.generator()
        with generator.lease(1) as lease:
            lease.advance(self.ids)
            projected = lease._decoder.backbone.layers[19].self_attn.v_proj
            with self.assertRaisesRegex(RuntimeError, "Inactive"):
                projected(np.ones((1, 3, 8), dtype=np.float16))
        with patch.object(Decoder, "advance", return_value=np.zeros((1, 13))):
            with self.assertRaisesRegex(RuntimeError, "all four"):
                next(generator.stream(PROMPT, 3, {12}, 2))
        self.assertFalse(self.model.caches[-1])


@unittest.skipUnless(os.environ.get("RUN_TONE_ATTENTION_MLX") == "1", "Opt-in MLX parity")
class MLXAttentionTests(unittest.TestCase):
    def test_real_modules_and_compiled_attention_match_independent_torch(self):
        apple.require_precision()
        import mlx.core as mx
        import mlx.nn as nn

        parity(self, mx, decoder(mx, nn.Module, nn.Linear))

    @unittest.skipUnless(os.environ.get("RUN_TONE_ATTENTION_QWEN") == "1", "Opt-in MLX-LM")
    def test_native_rotary_positions_and_kv_match_exactly_foldable_projection(self):
        apple.require_precision()
        import mlx.core as mx
        from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs

        from inkling_duplex.apple_generation import AppleDecoder

        mx.random.seed(39)
        text = TextModel(
            TextModelArgs(
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=24,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=4,
                vocab_size=13,
                full_attention_interval=1,
                rope_parameters=None,
                partial_rotary_factor=1,
                tie_word_embeddings=True,
            )
        )
        text.set_dtype(mx.float16)
        params = state()
        folded = []
        for i in (19, 23):
            for name in ("v_proj", "o_proj"):
                projection = getattr(text.model.layers[i].self_attn, name)
                projection.weight = mx.zeros_like(projection.weight)
                rows, columns = projection.weight.shape
                key = f"projections.{i}_{name}."
                a = params[key + "A"] = np.eye(4, columns, dtype=np.float32)
                b = params[key + "B"] = np.eye(rows, 4, dtype=np.float32) / 8
                params[key + "G"][:] = np.array([-1, -0.5, 0.5, 1])[:, None]
                folded.append((projection, mx.array(2 * b @ a, dtype=mx.float16)))
        text.eval()
        text.freeze()
        model = AppleDecoder(SimpleNamespace(language_model=text))
        generator = apple.AttentionGenerator(model, params, layout=TINY)
        ids = [mx.array([row], dtype=mx.int32) for row in (PROMPT, [6], [5])]
        with generator.lease(3) as lease:
            actual = [np.asarray(lease.advance(row)) for row in ids]
            kv = {}
            for i in (19, 23):
                self.assertEqual(lease._cache[i].offset, 5)
                kv[i] = tuple(np.asarray(x) for x in lease._cache[i].keys_and_values())
        for projection, expected in folded:
            self.assertFalse(mx.any(projection.weight != 0).item())
            projection.weight = expected
        cache = text.make_cache()
        for row, result in zip(ids, actual, strict=True):
            np.testing.assert_array_equal(result, np.asarray(model.advance(row, cache)))
        for i in (19, 23):
            for expected, result in zip(cache[i].keys_and_values(), kv[i], strict=True):
                np.testing.assert_array_equal(result, np.asarray(expected))
