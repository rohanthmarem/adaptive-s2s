import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from inkling_duplex.tone_mlx import LABELS, Layout, ToneMLX, code_weights


TINY = Layout(width=3, rank=2, size=3, vocab=9, reserved_start=7)
IDS = np.array([6, 1, 4], dtype=np.int64)


def fixture():
    return {
        "A": np.array([[0.5, -0.25, 1], [-1, 0.125, 0.5]], np.float32),
        "b": np.array([0.25, -0.375], np.float32),
        "G": np.array([[2, 1], [-1, 3], [1, -1], [0, -2]], np.float32),
        "B": np.array([[1, -1], [-2, 0.5], [0.25, 1.5]], np.float32),
    }


def oracle(state, ids, hidden, base, codes, *, static=False):
    a, b, g, output = (state[k].astype(np.float64) for k in ("A", "b", "G", "B"))
    expected = base.astype(np.float64)
    for i, (row, code) in enumerate(zip(hidden, codes, strict=True)):
        x = np.ones_like(row, dtype=np.float64) if static else row.astype(np.float64)
        x /= np.sqrt(x.dot(x) / len(x) + 1e-6)
        features = np.tanh(a @ x + b)
        rows = np.stack([output @ (features * entry) for entry in g])
        rows -= rows.mean(axis=0)
        delta = rows[code] if np.ndim(code) == 0 else np.average(rows, axis=0, weights=code)
        for token, value in zip(ids, delta, strict=True):
            expected[i, token] += value
    return expected.astype(np.float32)


class ToneInputsTests(unittest.TestCase):
    def test_registered_layout_and_code_order(self):
        self.assertEqual(Layout(), Layout(1024, 8, 4096, 248320, 248044))
        self.assertEqual(LABELS, ("neutral", "happy", "sad", "angry"))
        expected = np.eye(4, dtype=np.float32)[[2, 1, 0, 3]]
        for codes in ([2, 1, 0, 3], expected.astype(np.float64)):
            weights = code_weights(codes)
            self.assertEqual(weights.dtype, np.float32)
            np.testing.assert_array_equal(weights, expected)

    def test_rejects_invalid_layout(self):
        for key, value in (
            ("width", True),
            ("rank", 0),
            ("size", 8),
            ("vocab", 6),
            ("reserved_start", -1),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replace(TINY, **{key: value})

    def test_rejects_invalid_codes_and_unnormalized_posteriors(self):
        for codes in (
            1,
            [],
            [False],
            [0.0],
            [-1],
            [4],
            [[0]],
            [[0.5, 0.5]],
            np.empty((0, 4)),
            np.ones((1, 1, 4)),
            [[0.0] * 4],
            [[0.24] * 4],
            [[1.1, -0.1, 0.0, 0.0]],
            [[np.inf, 0, 0, 0]],
            [[0.2, np.nan, 0.3, 0.5]],
        ):
            with self.subTest(codes=codes), self.assertRaises(ValueError):
                code_weights(codes)

    def test_rejects_duplicate_reserved_or_misaligned_support_before_mlx(self):
        for ids in (
            IDS[:2],
            IDS[:, None],
            IDS.astype(np.float32),
            IDS.astype(np.int32),
            np.array([6, 1, 1]),
            np.array([0, -1, 3]),
            np.array([7, 2, 0]),
            np.array([1, 2, 2**32 + 3]),
        ):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                ToneMLX(fixture(), ids, layout=TINY)

    def test_rejects_unaligned_or_nonfinite_state_before_mlx(self):
        state = fixture()
        for name, array in state.items():
            for value in (array[:-1], array.astype(np.float16), array * np.nan):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    ToneMLX({**state, name: value}, IDS, layout=TINY)
        for invalid in ({}, {**state, "unused": 1}, None):
            with self.assertRaises(ValueError):
                ToneMLX(invalid, IDS, layout=TINY)
        with self.assertRaises(ValueError):
            ToneMLX(state, IDS, layout=TINY, static=1)

    def test_oracle_can_promote_or_remove_the_original_winner(self):
        hidden = np.zeros((4, 3), np.float16)
        base = np.zeros((4, 9), np.float16)
        base[:, 2] = 0.625
        scores = oracle(fixture(), IDS, hidden, base, range(4))
        self.assertEqual(scores.argmax(axis=1).tolist(), [6, 2, 4, 4])
        np.testing.assert_allclose(scores.mean(axis=0), base[0], atol=2e-7)
        base[:, 6] = 0.6875
        scores = oracle(fixture(), IDS, hidden, base, range(4))
        self.assertEqual(scores.argmax(axis=1).tolist(), [6, 6, 4, 4])


@unittest.skipUnless(os.environ.get("RUN_TONE_MLX") == "1", "requires explicit MLX run")
class ToneMLXTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx

        cls.mx = mx

    def test_full_logits_for_hard_soft_and_static_against_four_class_oracle(self):
        mx = self.mx
        hard = np.arange(4, dtype=np.int32)
        soft = np.array(
            [
                [0.1, 0.2, 0.3, 0.4],
                [0.25] * 4,
                [0.5, 0.0, 0.0, 0.5],
                [0.0, 1.0, 0.0, 0.0],
            ]
        )
        rows = [[0, 0, 0], [0.001, 0, 0], [2, 5, -1], [-3, 4, 1]]
        for static in (True, False):
            head = ToneMLX(fixture(), IDS, layout=TINY, static=static)
            for dtype in (np.float16, np.float32):
                hidden = np.array(rows, dtype=dtype)
                base = np.linspace(-0.8, 0.8, 36, dtype=dtype).reshape(4, 9)
                x, y = mx.array(hidden), mx.array(base)
                for codes in (hard, np.eye(4), soft):
                    with self.subTest(static=static, dtype=dtype, soft=codes.ndim == 2):
                        tone = head.prepare(codes)
                        logits = head(x, y, tone)
                        choice = head.argmax(x, y, tone)
                        expected = oracle(fixture(), IDS, hidden, base, codes, static=static)
                        self.assertEqual(logits.dtype, mx.float32)
                        self.assertEqual(choice.shape, (4,))
                        actual = np.asarray(logits)
                        np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=1e-5)
                        outside = [0, 2, 3, 5, 7, 8]
                        np.testing.assert_array_equal(actual[:, outside], base[:, outside])
                        np.testing.assert_array_equal(np.asarray(choice), expected.argmax(1))
                        np.testing.assert_array_equal(np.asarray(y), base)

    def test_registered_dimensions_can_flip_a_reserved_winner_without_adjusting_it(self):
        mx = self.mx
        layout = Layout()
        state = {
            "A": np.zeros((8, 1024), np.float32),
            "b": np.zeros(8, np.float32),
            "G": np.zeros((4, 8), np.float32),
            "B": np.zeros((4096, 8), np.float32),
        }
        self.assertEqual(sum(v.size for v in state.values()), 41000)
        state["A"][-1, -1] = 1 / 32
        state["G"][-1, -1] = 2
        state["B"][-1, -1] = 1
        ids = np.arange(layout.size, dtype=np.int64) * 47
        ids[-1] = layout.reserved_start - 1
        hidden = np.zeros((1, layout.width), np.float16)
        hidden[0, -1] = 1
        base = np.full((1, layout.vocab), -0.5, np.float16)
        base[0, layout.reserved_start + 1] = 0.5
        head = ToneMLX(state, ids)
        x, y = mx.array(hidden), mx.array(base)
        self.assertEqual(head.argmax(x, y, bypass=True).tolist(), [248045])
        tone = head.prepare([3])
        actual = np.asarray(head(x, y, tone))
        expected = oracle(state, ids, hidden, base, [3])
        np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=1e-5)
        self.assertEqual(head.argmax(x, y, tone).tolist(), [248043])
        self.assertEqual(actual[0, 248045], 0.5)

    def test_bypass_preserves_identity_and_uses_real_classifier(self):
        mx = self.mx
        head = ToneMLX(fixture(), IDS, layout=TINY)
        for dtype in (mx.float16, mx.float32):
            raw = mx.array([[-0.0, -2, 8, 0, 0, 9, 1, 0, -np.inf]], dtype=dtype)
            self.assertIs(head(None, raw, bypass=True), raw)
            self.assertEqual(head.argmax(None, raw, bypass=True).tolist(), [5])
            self.assertIs(head(None, raw, head.prepare([3]), bypass=True), raw)

    def test_full_vocabulary_winners_and_first_id_ties(self):
        mx = self.mx
        state = fixture()
        state["B"][:] = [1, 0]
        layout = replace(TINY, vocab=248320, reserved_start=248044)
        ids = np.array([197712, 256, 9011], np.int64)
        head = ToneMLX(state, ids, layout=layout)
        hidden = mx.zeros((5, 3), mx.float16)
        base = np.zeros((5, layout.vocab), np.float16)
        base[1, [2, 248045]] = 4
        base[2, ids] = 0.125
        base[3, 248045] = 8
        base[4, ids] = -1
        base[4, [2, 248045]] = -1
        tone = head.prepare([0, 0, 1, 3, 0])
        result = head.argmax(hidden, mx.array(base), tone)
        self.assertEqual(result.tolist(), [256, 2, 0, 248045, 0])
        uniform = head.prepare(np.full((5, 4), 0.25))
        neutral = head.argmax(hidden, mx.array(base), uniform)
        self.assertEqual(neutral.tolist(), [0, 2, 256, 248045, 0])

    def test_tiny_tied_model_autoregressive_choices_and_snapshot_ownership(self):
        mx = self.mx
        weights = fixture()
        ids = IDS.copy()
        head = ToneMLX(weights, ids, layout=TINY)
        codes = np.array([0, 2], np.int32)
        tone = head.prepare(codes)
        weights["B"].fill(0)
        ids[:] = 0
        codes[:] = 1
        table = np.array(
            [
                [0, 0, 0],
                [1, 0, 2],
                [2, -1, 1],
                [0, 1, 0],
                [1, 1, -1],
                [1, 1, 0],
                [-1, 0, -1],
                [0, -2, 0],
                [2, 0, 2],
            ],
            np.float16,
        ) / np.float16(4)
        embedding = mx.array(table)
        cpu_next = np.array([0, 0])
        gpu_next = mx.array([0, 0])
        expected, actual = [], []
        for _ in range(4):
            hidden = table[cpu_next]
            scores = oracle(fixture(), IDS, hidden, hidden @ table.T, [0, 2])
            cpu_next = scores.argmax(1)
            expected.append(cpu_next)
            x = mx.take(embedding, gpu_next, axis=0)
            gpu_next = head.argmax(x, x @ embedding.T, tone)
            actual.append(gpu_next)
        self.assertEqual(expected[0].tolist(), [6, 4])
        np.testing.assert_array_equal(np.asarray(mx.stack(actual)), np.stack(expected))

    def test_code_changes_reuse_the_compiled_graph(self):
        mx = self.mx
        compile_graph = mx.compile
        traces = []

        def counting_compile(fn):
            def traced(*args):
                traces.append(tuple(value.shape for value in args))
                return fn(*args)

            return compile_graph(traced)

        with patch.object(mx, "compile", counting_compile):
            head = ToneMLX(fixture(), IDS, layout=TINY)
            x = mx.zeros((1, 3), mx.float16)
            y = mx.zeros((1, 9), mx.float16)
            first = head.argmax(x, y, head.prepare([0])).tolist()
            self.assertTrue(traces)
            warm = len(traces)
            last = head.argmax(x, y, head.prepare([2])).tolist()
            soft = head.argmax(x, y, head.prepare([[0.0, 0.0, 1.0, 0.0]])).tolist()
            self.assertEqual((first, last, soft), ([6], [4], [4]))
            self.assertEqual(len(traces), warm)

    def test_invalid_token_step_metadata_and_cross_head_gate(self):
        mx = self.mx
        head = ToneMLX(fixture(), IDS, layout=TINY)
        x, y = mx.ones((1, 3)), mx.ones((1, 9))
        other = ToneMLX(fixture(), IDS, layout=TINY)
        tone = head.prepare([0])
        for hidden, base, codes in (
            (x, y, None),
            (x, y, [0]),
            (x, y, other.prepare([1])),
            (x, y, head.prepare([1, 2])),
            (x[:, :2], y, tone),
            (x, y[:, :8], tone),
            (x[0], y, tone),
            (x, y[0], tone),
            (x.astype(mx.int32), y, tone),
            (x, y.astype(mx.int32), tone),
            (mx.ones((2, 3)), y, tone),
        ):
            with self.assertRaises(ValueError):
                head(hidden, base, codes)
        with self.assertRaises(ValueError):
            head(x, y, tone, bypass=1)
