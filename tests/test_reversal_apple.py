import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from inkling_duplex import reversal_apple as apple
from inkling_duplex import tone_attention_apple as runtime


TINY = dict(_WIDTH=4, _INTERMEDIATE=8, _VOCAB=13, STOPS=(11, 12))


def state(second=3):
    result = {}
    for i in (22, 23):
        result[f"branches.{i}.a"] = np.eye(4, 8, dtype=np.float32)
        result[f"branches.{i}.b"] = np.zeros((4, 4), dtype=np.float32)
    result["branches.22.b"][1, 0] = 2
    result["branches.23.b"][2, 1] = second
    return result


class Core:
    float16, float32, int32 = np.float16, np.float32, np.int32
    array = staticmethod(np.array)
    concatenate = staticmethod(np.concatenate)
    eval = staticmethod(lambda *values: None)
    compile = staticmethod(lambda fn: fn)
    all = staticmethod(np.all)
    isfinite = staticmethod(np.isfinite)
    argmax = staticmethod(np.argmax)


class Module:
    training = False


class Linear(Module):
    def __init__(self, inputs, outputs, bias):
        self.weight = np.eye(outputs, inputs, dtype=np.float16)

    def __call__(self, x):
        return x @ self.weight.T


class Decoder:
    def __init__(self, mx=Core, module=Module, linear=Linear):
        self.mx = mx
        self.caches = []
        self.trace = []
        self.backbone = module()
        self.backbone.layers = [module() for _ in range(24)]
        self.backbone.embed_tokens = module()
        table = np.zeros((13, 4), dtype=np.float16)
        table[1:5] = np.eye(4)
        self.backbone.embed_tokens.weight = mx.array(table)
        for i in (22, 23):
            block = self.backbone.layers[i]
            block.is_linear = i == 22
            block.mlp = module()
            down = block.mlp.down_proj = linear(8, 4, bias=False)
            down.weight = mx.array(np.eye(4, 8, dtype=np.float16))
        if hasattr(self.backbone, "eval"):
            self.backbone.eval()
            self.backbone.freeze()
        self.text = SimpleNamespace(
            model=self.backbone,
            training=False,
            args=SimpleNamespace(tie_word_embeddings=True, hidden_size=4, vocab_size=13),
            make_cache=self.make_cache,
        )

    def make_cache(self):
        cache = [[] for _ in range(24)]
        self.caches.append(cache)
        return cache

    def advance(self, ids, cache, embeddings=None):
        if embeddings is not None:
            raise AssertionError("Expected native token inputs")
        table = self.backbone.embed_tokens.weight
        hidden = table[ids]
        for i in (22, 23):
            wide = self.mx.concatenate((hidden, hidden), axis=-1)
            hidden = self.backbone.layers[i].mlp.down_proj(wide)
            cache[i].append(hidden)
        self.trace.append((np.asarray(ids).tolist()[0], cache, np.asarray(hidden)))
        return hidden[:, -1] @ table.T


def cancellation(test, model):
    params = state()
    params["branches.22.b"][0, 0] = 2**-13 - 1
    params["branches.23.b"][2, 1] = 3 + 2**-13
    generator = apple.ReversalGenerator(model, params)
    with generator.stream([2, 1], cap=2) as stream:
        test.assertEqual([event.token_id for event in stream], [3, 3])
    for tokens, _, actual in model.trace:
        expected = np.eye(4, dtype=np.float16)[np.array(tokens) - 1][None]
        for i in (22, 23):
            wide = np.tile(expected, (1, 1, 2)).astype(np.float32)
            a, b = (params[f"branches.{i}.{name}"] for name in ("a", "b"))
            delta = np.einsum("...k,rk,dr->...d", wide, a, b)
            expected = (expected.astype(np.float32) + delta).astype(np.float16)
        test.assertEqual(actual.dtype, np.float16)
        np.testing.assert_array_equal(actual, expected)
    test.assertEqual(model.trace[0][2][0, -1, 0], 2**-13)


class ReversalAppleTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(apple, **TINY))
        self.enterContext(patch.object(runtime, "_runtime", return_value=(Core, Linear)))
        self.enterContext(patch.object(runtime, "sys", SimpleNamespace(modules={"mlx.core": Core})))
        self.enterContext(patch.object(runtime, "_INITIAL_PRECISION", "0"))
        self.enterContext(patch.dict(os.environ, MLX_ENABLE_TF32="0"))
        self.model = Decoder()

    def test_precision_gate_at_construction_and_during_decode(self):
        with patch.object(runtime, "_INITIAL_PRECISION", None):
            with self.assertRaises(RuntimeError):
                apple.ReversalGenerator(self.model)
        stream = apple.ReversalGenerator(self.model, state()).stream([1])
        with patch.dict(os.environ, MLX_ENABLE_TF32="1"):
            with self.assertRaises(RuntimeError):
                next(stream)
        self.assertTrue(stream.closed)
        self.assertEqual(self.model.trace, [])
        self.assertFalse(self.model.caches[-1])

    def test_mixed_precision_projection_on_every_prompt_and_continuation_position(self):
        cancellation(self, self.model)

    def test_unpadded_256_token_prompt_enters_once_then_own_tokens_only(self):
        prompt = np.array([4] * 255 + [1], dtype=np.int64)
        generator = apple.ReversalGenerator(self.model, state())
        with generator.stream(prompt, cap=3) as stream:
            expected = prompt.tolist()
            prompt.fill(4)
            events = list(stream)
        self.assertEqual([row[0] for row in self.model.trace], [expected, [3], [3]])
        self.assertEqual([e.token_id for e in events], [3, 3, 3])
        self.assertEqual([e.index for e in events], [0, 1, 2])
        self.assertEqual([e.finish_reason for e in events], [None, None, "length"])
        self.assertTrue(all(row[1] is self.model.caches[0] for row in self.model.trace))
        self.assertEqual(self.model.caches, [[]])

    def test_snapshots_and_interleaved_streams_share_no_state_with_base_or_each_other(self):
        params = state()
        for tensor in params.values():
            tensor.setflags(write=False)
        original = [b.mlp.down_proj for b in self.model.backbone.layers[-2:]]
        trained = apple.ReversalGenerator(self.model, params)
        for tensor in params.values():
            self.assertFalse(tensor.flags.writeable)
            tensor.setflags(write=True)
            tensor.fill(0)
        other = apple.ReversalGenerator(self.model, state(0))
        base = apple.ReversalGenerator(self.model)
        with trained.stream([1]) as a, other.stream([1]) as b, base.stream([1]) as c:
            self.assertEqual([next(s).token_id for s in (a, b, c, a, b, c)], [3, 2, 1] * 2)
            self.assertEqual(len({id(cache) for cache in self.model.caches}), 3)
            for old, block in zip(original, self.model.backbone.layers[-2:], strict=True):
                self.assertIs(old, block.mlp.down_proj)
            trained.invalidate()
            with self.assertRaises(RuntimeError):
                next(a)
            self.assertFalse(self.model.caches[0])
            self.assertEqual(next(b).token_id, 2)
            self.assertEqual(next(c).token_id, 1)
        with trained.stream([1]) as fresh:
            self.assertEqual(next(fresh).token_id, 3)
        self.assertEqual(self.model.caches, [[], [], [], []])

    def test_both_terminal_tokens_returned_even_on_final_step_and_ties_choose_first(self):
        generator = apple.ReversalGenerator(self.model)
        for stop in (11, 12):
            logits = np.zeros((1, 13), dtype=np.float16)
            logits[0, stop:] = 1
            with patch.object(Decoder, "advance", return_value=logits) as step:
                with generator.stream([1], cap=1) as stream:
                    (event,) = stream
                    self.assertEqual(
                        (event.token_id, event.finish_reason, event.is_stop), (stop, "stop", True)
                    )
                step.assert_called_once()
            self.assertFalse(self.model.caches[-1])

    def test_unsafe_prompts_and_caps_rejected_before_cache_creation(self):
        generator = apple.ReversalGenerator(self.model)
        for prompt in ([], [0] * 257, [1] * 224 + [-1], [13], [False], [1.0], {1}, [[1]]):
            with self.assertRaises(ValueError):
                generator.stream(prompt)
        for cap in (0, 193, True, 1.0):
            with self.assertRaises(ValueError):
                generator.stream([1], cap=cap)
        self.assertEqual(self.model.caches, [])

    def test_strict_state_and_native_model_contract(self):
        key = "branches.22.a"
        missing = state()
        missing.pop(key)
        for bad in (missing, {}, state() | {"x": 1}, [state()]):
            with self.assertRaises(ValueError):
                apple.ReversalGenerator(self.model, bad)
        for value in (
            np.ones((4, 8)),
            np.zeros((8, 4), "f"),
            np.full((4, 8), np.nan, "f"),
            np.ma.array(np.ones((4, 8), "f")),
        ):
            with self.assertRaises(ValueError):
                apple.ReversalGenerator(self.model, state() | {key: value})
        down = self.model.backbone.layers[22].mlp.down_proj
        for field, value in (
            ("training", True),
            ("weight", down.weight.astype(np.float32)),
            ("weight", self.model.backbone.layers[23].mlp.down_proj.weight),
        ):
            with patch.object(down, field, value), self.assertRaises(ValueError):
                apple.ReversalGenerator(self.model, state())
        self.model.text.args.tie_word_embeddings = False
        with self.assertRaises(ValueError):
            apple.ReversalGenerator(self.model)

    def test_bad_logits_and_skipped_sites_never_emit(self):
        generator = apple.ReversalGenerator(self.model)
        for logits in (
            np.full((1, 13), np.nan, np.float16),
            np.zeros((1, 12), np.float16),
            np.zeros((1, 13), np.float32),
        ):
            with patch.object(Decoder, "advance", return_value=logits):
                with self.assertRaises((FloatingPointError, ValueError)):
                    next(generator.stream([1]))
            self.assertFalse(self.model.caches[-1])
        with patch.object(Decoder, "advance", return_value=np.zeros((1, 13), np.float16)):
            with self.assertRaises(RuntimeError):
                next(apple.ReversalGenerator(self.model, state()).stream([1]))
        self.assertFalse(self.model.caches[-1])

    def test_expiry_during_materialization_discards_unpublished_token(self):
        generator = apple.ReversalGenerator(self.model, state())
        alive = True

        def revoke(*_):
            nonlocal alive
            alive = False

        stream = generator.stream([1], current=lambda: alive)
        with patch.object(Core, "eval", side_effect=revoke):
            with self.assertRaises(RuntimeError):
                next(stream)
        self.assertTrue(stream.closed)
        self.assertFalse(self.model.caches[-1])


class P41ContractTests(unittest.TestCase):
    def test_native_dimensions_and_precision_are_locked(self):
        self.assertEqual((apple._WIDTH, apple._INTERMEDIATE, apple._VOCAB), (1024, 3584, 248320))
        self.assertEqual(apple.STOPS, (248046, 248044))
        with patch.dict(sys.modules, {"mlx.core": object()}):
            with self.assertRaisesRegex(RuntimeError, "before importing"):
                runtime._runtime.__wrapped__()


@unittest.skipUnless(os.environ.get("RUN_REVERSAL_MLX") == "1", "Opt-in MLX parity")
class ReversalMLXTests(unittest.TestCase):
    def test_compiled_mixed_precision_against_independent_numpy(self):
        apple.require_precision()
        import mlx.core as mx
        import mlx.nn as nn

        with patch.multiple(apple, **TINY):
            cancellation(self, Decoder(mx, nn.Module, nn.Linear))

    @unittest.skipUnless(os.environ.get("RUN_REVERSAL_QWEN") == "1", "Opt-in MLX-LM")
    def test_native_qwen_greedy_logits_match_exactly_foldable_deltas(self):
        apple.require_precision()
        import mlx.core as mx
        from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs

        from inkling_duplex.apple_generation import AppleDecoder

        mx.random.seed(41)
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
        params = {}
        folded = []
        for i in (22, 23):
            projection = text.model.layers[i].mlp.down_proj
            projection.weight = mx.zeros_like(projection.weight)
            a = params[f"branches.{i}.a"] = np.eye(4, 16, dtype=np.float32)
            b = params[f"branches.{i}.b"] = np.eye(8, 4, dtype=np.float32) / 8
            folded.append((projection, mx.array(b @ a, dtype=mx.float16)))
        text.eval()
        text.freeze()
        decoder = AppleDecoder(SimpleNamespace(language_model=text))
        native = AppleDecoder.advance
        logits = []

        def record(model, *args):
            values = native(model, *args)
            logits.append(np.asarray(values))
            return values

        with patch.multiple(apple, _WIDTH=8, _INTERMEDIATE=16, _VOCAB=13, STOPS=(11, 12)):
            with patch.object(AppleDecoder, "advance", record):
                generator = apple.ReversalGenerator(decoder, params)
                with generator.stream([3, 2, 7], cap=4) as stream:
                    actual = [event.token_id for event in stream]
            for projection, expected in folded:
                self.assertFalse(mx.any(projection.weight != 0).item())
                projection.weight = expected
            cache = text.make_cache()
            tokens = [3, 2, 7]
            for token, row in zip(actual, logits, strict=True):
                reference = decoder.advance(mx.array([tokens], dtype=mx.int32), cache)
                np.testing.assert_array_equal(row, np.asarray(reference))
                self.assertEqual(token, int(mx.argmax(reference).item()))
                tokens = [token]
