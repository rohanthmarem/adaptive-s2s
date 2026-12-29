import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from inkling_duplex import tone_mlx
from inkling_duplex.reply_accel import Q8Embedding, q8_generator
from scripts.v6_tone_generate import ToneGenerator
from scripts.v6_tone_prefetch import PrefetchGenerator
from tests.test_v6_tone_generate import Array, Text, numpy_backend


LAYOUT = tone_mlx.Layout(width=128, rank=1, size=2, vocab=32, reserved_start=30)
STOPS = (30, 31)
PROMPT = [5, 1]


def weights():
    matrix = np.zeros((32, 128), np.float16)
    matrix[1, 0] = 1
    matrix[1, 2] = 0.03125
    matrix[[7, 11], 0] = 1
    matrix[7, 64] = matrix[11, 65] = 1
    matrix[29, 0] = 2
    matrix[29, 66] = 1
    matrix[30, [64, 66]] = matrix[31, 65] = 8
    return matrix


def head():
    state = {
        "A": np.eye(1, LAYOUT.width, dtype=np.float32),
        "b": np.zeros(1, np.float32),
        "G": np.array([[1], [-1], [0], [0]], np.float32),
        "B": np.array([[2], [-2]], np.float32),
    }
    return tone_mlx.ToneMLX(state, np.array([11, 7], np.int64), layout=LAYOUT)


class Embedding:
    def __init__(self):
        self.weight = Array(weights())

    def __call__(self, ids):
        return self.weight[ids]

    def as_linear(self, hidden):
        return hidden @ self.weight.T


class Backbone:
    def __init__(self, embedding):
        self.embed_tokens = embedding
        self.training = False
        self.calls = []

    def __call__(self, ids, *, cache):
        slot, = cache
        self.calls.append((slot.serial, ids[0].tolist()))
        return self.embed_tokens(ids)


def generator(embedding):
    text = Text()
    text.args.hidden_size = LAYOUT.width
    text.args.vocab_size = LAYOUT.vocab
    text.model = Backbone(embedding)
    with patch.object(tone_mlx, "Layout", return_value=LAYOUT):
        result = ToneGenerator(SimpleNamespace(text=text))
    result._head = head()
    return result


def decisions(model, cue, cap=5):
    with model.stream(PROMPT, cue, STOPS, cap) as stream:
        return [(e.token_id, e.finish_reason) for e in stream]


def pack(matrix, *, group_size, bits, mode):
    if (group_size, bits, mode) != (64, 8, "affine"):
        raise AssertionError("Unexpected quantization settings")
    groups = matrix.reshape(matrix.shape[0], -1, group_size)
    scales = Array(np.broadcast_to(np.array([0.125, 0.25], np.float16), groups.shape[:2]))
    biases = Array(np.full_like(scales, -4))
    codes = np.rint((groups - biases[..., None]) / scales[..., None]).astype(np.uint8)
    return codes.reshape(matrix.shape).view(np.uint32), scales, biases


def project(hidden, codes, scales, biases, *, transpose, group_size, bits, mode):
    if (transpose, group_size, bits, mode) != (True, 64, 8, "affine"):
        raise AssertionError("Unexpected projection settings")
    values = codes.view(np.uint8).reshape(*scales.shape, group_size)
    rows = values.astype(np.float16) * scales[..., None] + biases[..., None]
    return Array(hidden @ rows.reshape(len(codes), -1).T)


class ReplyAccelTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, MLX_ENABLE_TF32="0"))
        runtime = numpy_backend()
        self.enterContext(patch.dict(sys.modules, runtime))
        self.mx = runtime["mlx.core"]
        self.mx.uint32 = np.uint32
        self.mx.quantize = Mock(side_effect=pack)
        self.mx.quantized_matmul = Mock(side_effect=project)
        self.mx.eval = Mock()
        self.mx.async_eval = Mock()
        self.embedding = Embedding()
        self.dense = generator(self.embedding)

    def test_setup_materializes_one_packed_head_and_accounts_for_metadata(self):
        view, cost = q8_generator(self.dense)
        self.assertIsNot(view, self.dense)
        self.assertEqual(cost.dense_bytes, 32 * 128 * 2)
        self.assertEqual(cost.packed_bytes, 32 * (128 + 2 * 4))
        self.assertGreaterEqual(cost.pack_s, 0)
        self.assertEqual(self.mx.quantize.call_count, 1)
        self.assertTrue(self.mx.eval.called)
        self.mx.quantized_matmul.assert_not_called()
        self.assertEqual(self.dense._text.slots, [])
        for _ in range(2):
            self.assertEqual(decisions(view, 0), [(11, None), (31, "stop")])
        self.assertEqual(self.mx.quantize.call_count, 1)
        self.assertEqual(self.mx.quantized_matmul.call_count, 4)
        self.assertEqual(self.mx.eval.call_count, 5)

    def test_lookup_keeps_unrepresentable_input_and_classifier_reads_all_rows(self):
        split = Q8Embedding(self.embedding)
        ids = Array([[1, 7], [29, 11]], np.int32)
        np.testing.assert_array_equal(split(ids), weights()[ids])
        hidden = Array(np.eye(128, dtype=np.float16)[[2, 65, 0]])
        expected = weights()
        expected[1, 2] = 0
        scores = split.as_linear(hidden)
        self.assertEqual(scores.shape, (3, 32))
        np.testing.assert_array_equal(scores, hidden @ expected.T)
        np.testing.assert_array_equal(self.embedding.weight, weights())
        self.assertEqual(split(ids)[0, 0, 2], 0.03125)

    def test_packed_only_view_does_not_mutate_the_reference_or_recompute_dense_logits(self):
        original = self.dense._text.model
        with patch.object(self.embedding, "as_linear", side_effect=AssertionError):
            view, _ = q8_generator(self.dense)
            self.assertEqual(decisions(view, None), [(29, None), (30, "stop")])
        self.assertIs(self.dense._text.model, original)
        self.assertIs(original.embed_tokens, self.embedding)
        self.assertEqual(decisions(self.dense, None), [(29, None), (30, "stop")])
        self.assertEqual(self.mx.quantized_matmul.call_count, 2)
        self.assertEqual(original.calls, [(0, PROMPT), (0, [29]), (1, PROMPT), (1, [29])])

    def test_original_tone_correction_caches_and_both_stop_ids(self):
        view, _ = q8_generator(self.dense)
        for cue, first, stop in (
            (None, 29, 30), (0, 11, 31), (1, 7, 30), (2, 29, 30),
            ([0.875, 0.125, 0, 0], 11, 31), ([0, 1, 0, 0], 7, 30),
        ):
            with self.subTest(cue=cue):
                expected = [(first, None), (stop, "stop")]
                self.assertEqual(decisions(view, cue, cap=2), expected)
                self.assertEqual(decisions(self.dense, cue), expected)
        self.assertTrue(all(slot() is None for slot in self.dense._text.slots))

    def test_plain_generator_can_only_bypass_tone(self):
        self.dense._head = None
        view, _ = q8_generator(self.dense)
        with self.assertRaises(ValueError):
            view.stream(PROMPT, 0, STOPS, 2)
        self.assertFalse(self.dense._text.slots)
        self.assertEqual(decisions(view, None), [(29, None), (30, "stop")])

    def test_simulated_rounding_can_change_a_small_margin_to_a_tie(self):
        self.embedding.weight[28, 0] = 1.96875
        view, _ = q8_generator(self.dense)
        self.assertEqual(decisions(self.dense, None, 1), [(29, "length")])
        self.assertEqual(decisions(view, None, 1), [(28, "length")])

    def test_consumer_close_and_nonfinite_logits_retire_only_the_current_cache(self):
        view, _ = q8_generator(self.dense)
        with view.stream(PROMPT, 0, STOPS, 4) as left, view.stream(PROMPT, 1, STOPS, 4) as right:
            self.assertEqual(next(left).token_id, 11)
            left.close()
            self.assertEqual(list(left), [])
            self.assertEqual(next(right).token_id, 7)
            bad = Array(np.zeros((1, LAYOUT.vocab), np.float16))
            bad[0, -1] = np.nan
            self.mx.quantized_matmul.side_effect = lambda *a, **k: bad
            with self.assertRaises(FloatingPointError):
                next(right)
            self.assertTrue(right.closed)
        self.assertEqual(self.mx.quantized_matmul.call_count, 3)
        self.assertEqual(decisions(self.dense, 0), [(11, None), (31, "stop")])

    def test_prefetch_view_uses_the_same_projection_and_discards_after_stop(self):
        view, _ = q8_generator(self.dense)
        ahead = PrefetchGenerator(view)
        self.assertEqual(decisions(ahead, 0), [(11, None), (31, "stop")])
        self.assertEqual(self.mx.quantized_matmul.call_count, 3)
        self.assertEqual(ahead.last["discarded"], 1)
        self.assertEqual(ahead.last["pending"], 0)

    def test_wrong_precision_incompatible_or_already_compressed_inputs_fail_before_pack(self):
        with patch.dict(os.environ, MLX_ENABLE_TF32="1"), self.assertRaisesRegex(RuntimeError, "TF32"):
            q8_generator(self.dense)
        with self.assertRaises(TypeError):
            q8_generator(PrefetchGenerator(self.dense))
        for target, field, bad in (
            (self.dense._text, "training", True),
            (self.dense._text.model, "training", True),
            (self.dense._text.args, "tie_word_embeddings", False),
            (self.dense._text.args, "hidden_size", 64),
            (self.dense._text.args, "vocab_size", 31),
        ):
            with patch.object(target, field, bad), self.assertRaises(ValueError):
                q8_generator(self.dense)
        self.mx.quantize.assert_not_called()
        view, _ = q8_generator(self.dense)
        with self.assertRaises(ValueError):
            q8_generator(view)
        self.assertEqual(self.mx.quantize.call_count, 1)

    def test_refuse_unaligned_empty_or_malformed_weights_before_pack(self):
        for matrix in (
            np.empty((0, 128), np.float16), np.empty((1, 0), np.float16),
            np.zeros((4, 63), np.float16), np.zeros((4, 128), np.float32),
            np.zeros((1, 4, 128), np.float16), np.zeros(128, np.float16),
        ):
            with self.subTest(shape=matrix.shape), patch.object(self.embedding, "weight", Array(matrix)):
                with self.assertRaises(ValueError):
                    Q8Embedding(self.embedding)
        self.mx.quantize.assert_not_called()

    def test_nonfinite_weights_cannot_be_hidden_by_integer_packing(self):
        for bad in (np.nan, -np.inf, np.inf):
            self.embedding.weight[-1, -1] = bad
            with self.assertRaises(FloatingPointError):
                q8_generator(self.dense)
        self.mx.quantize.assert_not_called()

    def test_reject_corrupt_packing_without_exposing_a_partially_prepared_view(self):
        codes, scales, biases = pack(self.embedding.weight, group_size=64, bits=8, mode="affine")
        self.mx.quantize.side_effect = None
        for packed in (
            (codes[:, :-1], scales, biases),
            (codes, scales.astype(np.float32), biases),
            (codes, scales, biases[:, :1]),
        ):
            self.mx.quantize.return_value = packed
            with self.assertRaises(ValueError):
                q8_generator(self.dense)
        self.mx.quantize.return_value = (codes, scales, Array(np.full_like(biases, np.nan)))
        with self.assertRaises(FloatingPointError):
            q8_generator(self.dense)
        self.assertEqual(decisions(self.dense, None), [(29, None), (30, "stop")])

    def test_hidden_dimension_and_dtype_checked_without_scheduling_a_projection(self):
        split = Q8Embedding(self.embedding)
        for hidden in (
            np.zeros((0, 128), np.float16), np.zeros((1, 64), np.float16),
            np.zeros((1, 128), np.int32), np.zeros((1, 2, 128), np.float16),
        ):
            with self.subTest(shape=hidden.shape), self.assertRaises(ValueError):
                split.as_linear(Array(hidden))
        self.mx.quantized_matmul.assert_not_called()


@unittest.skipUnless(os.environ.get("RUN_REPLY_ACCEL_MLX") == "1", "Opt-in MLX synthetic checks")
class NativeReplyAccelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("MLX_ENABLE_TF32") != "0":
            raise RuntimeError("Run in a fresh process with MLX_ENABLE_TF32=0")

    def test_q8_can_change_the_global_winner_even_with_every_token_present(self):
        import mlx.core as mx
        import mlx.nn as nn

        embedding = nn.Embedding(32, 128)
        matrix = np.zeros((32, 128), np.float16)
        matrix[:, 63] = 255
        matrix[5, 0], matrix[9, 0] = 1.875, 2
        embedding.weight = mx.array(matrix)
        hidden = mx.array(np.eye(1, 128, dtype=np.float16))
        raw = embedding.as_linear(hidden)
        candidate = Q8Embedding(embedding).as_linear(hidden)
        self.assertEqual(candidate.shape, raw.shape)
        self.assertEqual(mx.argmax(raw).item(), 9)
        self.assertEqual(mx.argmax(candidate).item(), 5)

    def test_mlx_projection_agrees_with_explicit_dequantization(self):
        import mlx.core as mx
        import mlx.nn as nn

        embedding = nn.Embedding(93, 128)
        rng = np.random.default_rng(771)
        matrix = rng.uniform(-0.25, 0.25, size=(93, 128)).astype(np.float16)
        embedding.weight = mx.array(matrix)
        split = Q8Embedding(embedding)
        ids = mx.array([0, 1, 92], dtype=mx.int32)
        np.testing.assert_array_equal(np.asarray(split(ids)), matrix[[0, 1, 92]])
        packed = mx.quantize(embedding.weight, group_size=64, bits=8, mode="affine")
        decoded = mx.dequantize(*packed, group_size=64, bits=8, mode="affine", dtype=mx.float32)
        for n in (1, 16):
            rows = matrix[:n]
            expected = rows.astype(np.float32) @ np.asarray(decoded).T
            actual = np.asarray(split.as_linear(mx.array(rows)))
            self.assertEqual(actual.shape, (n, 93))
            self.assertEqual(actual.dtype, np.float16)
            np.testing.assert_allclose(actual, expected, atol=0.003, rtol=0.003)
            np.testing.assert_array_equal(actual.argmax(1), np.arange(n))

    def test_mlx_tied_input_and_contextual_generation_use_the_same_stream(self):
        import mlx.core as mx
        import mlx.nn as nn

        embedding = nn.Embedding(LAYOUT.vocab, LAYOUT.width)
        embedding.weight = mx.array(weights())
        source = generator(embedding)
        view, cost = q8_generator(source)
        self.assertEqual(cost.packed_bytes, 32 * 136)
        for cue in (None, 0, 1, [0.875, 0.125, 0, 0]):
            self.assertEqual(decisions(view, cue), decisions(source, cue))
