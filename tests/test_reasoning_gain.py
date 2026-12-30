from types import SimpleNamespace
import unittest

import numpy as np

from inkling_duplex.reasoning_gain import (
    GainDecoder, GainToken, SITES, geometry, prepare, prepare_controls, projected,
)
from scripts.reasoning_gain_fit import (
    design, factors, nonlinear, qualify_slopes, ridge, secants, shuffled_rows,
)


def codes():
    return (1 + np.eye(4, 16) - np.eye(4, 16).mean(0)).astype(np.float32)


def fitted():
    rng = np.random.default_rng(713)
    x = rng.normal(size=(48, 960)).astype(np.float32)
    y = rng.normal(size=(48, 8)).astype(np.float32)
    ticks = np.arange(1, 49)
    state, voice, logits = factors(x, y, ticks)
    state.update(geometry(codes()))
    state.update(gain=np.eye(16), shuffled=-np.eye(16), logits=np.eye(16))
    return state, x, y, ticks, voice, logits


class GainTests(unittest.TestCase):
    def test_orthogonal_capped_and_identity(self):
        g = codes()
        system = geometry(g)
        self.assertEqual(system["rank"], 3)
        self.assertAlmostEqual(system["radius"], 0.5 * np.sqrt(0.75))
        delta = projected(np.stack((g[2] - g[1], np.arange(16))), system)
        np.testing.assert_allclose((g - g.mean(0)) @ delta.T, 0, atol=1e-7)
        np.testing.assert_allclose(delta[0], 0, atol=1e-7)
        self.assertAlmostEqual(np.linalg.norm(delta[1]), system["radius"], places=6)
        self.assertRaises(ValueError, geometry, np.ones((4, 16)))

    def test_unique_training_fit_matches_single_turn_inference(self):
        state, x, y, ticks, voice, logits = fitted()
        self.assertEqual(voice.shape, logits.shape)
        self.assertEqual(voice.shape, (48, 16))
        expected = projected(voice, state)
        other = projected(logits, state)
        for i in (0, 23, 47):
            token = prepare(x[i], y[i], int(ticks[i]), state)
            controls = prepare_controls(x[i], y[i], int(ticks[i]), state)
            self.assertEqual(token.code, controls["hard"].code)
            np.testing.assert_allclose(token.delta.ravel(), expected[i], atol=1e-6)
            np.testing.assert_allclose(controls["logits"].delta.ravel(), other[i], atol=1e-6)
            np.testing.assert_array_equal(controls["shuffled"].delta, -token.delta)
            self.assertFalse(token.delta.flags.writeable)
            self.assertFalse(controls["hard"].delta.any())

    def test_fixed_code_swap_and_soft(self):
        state, x, y, ticks, _, _ = fitted()
        a = prepare_controls(x[0], np.zeros(8), 3, state)
        b = prepare(x[1], np.eye(8)[3], 4, state)
        self.assertEqual((a["gain"].code, b.code), (3, 1))
        exchanged = a["gain"].swap(b)
        self.assertEqual(exchanged.code, 3)
        np.testing.assert_array_equal(exchanged.delta, b.delta)
        soft = a["soft"]
        np.testing.assert_allclose(
            codes()[soft.code] + soft.delta.ravel(),
            np.array([5, 1, 1, 1]) @ codes() / 8,
            atol=1e-7,
        )

    def test_reject_malformed_values(self):
        state, x, y, ticks, _, _ = fitted()
        for t in (0, -1, 1.2, True):
            self.assertRaises(ValueError, prepare, x[0], y[0], t, state)
        for bad in (x[0, :-1], x[0].astype(int), x[0] * np.nan, np.ma.array(x[0])):
            self.assertRaises(ValueError, prepare, bad, y[0], 5, state)
        self.assertRaises(ValueError, GainToken, True, np.zeros((4, 4)))
        self.assertRaises(ValueError, GainToken, 0, np.zeros(16))

    def test_bound_clone_preserves_stock_and_parent_invalidation(self):
        matrix = codes()
        fake = SimpleNamespace(
            _mx=SimpleNamespace(array=np.array), _mode="context", _generation=object(),
            _current=None, _weights={k: (object(), block) for k, block in zip(
                SITES, np.split(matrix, 4, axis=1), strict=True
            )},
        )
        token = GainToken(2, np.arange(16, dtype=np.float32).reshape(4, 4))
        decoder = GainDecoder(fake)
        view = decoder.bind(token)
        np.testing.assert_array_equal(decoder.gains(), matrix)
        for i, site in enumerate(SITES):
            self.assertIs(view.generator._weights[site][0], fake._weights[site][0])
            np.testing.assert_array_equal(
                view.generator._weights[site][1][2], matrix[2, 4 * i:4 * i + 4] + token.delta[i],
            )
        self.assertTrue(view.generator._current())
        fake._generation = object()
        self.assertFalse(view.generator._current())
        self.assertRaises(RuntimeError, decoder.bind, token)

    def test_signed_secants_and_rejected_in_span_slope(self):
        values = np.zeros((33, 2))
        values[1::2, 0] = np.arange(16)
        values[2::2, 0] = -np.arange(16)
        base, jacobian = secants(values)
        np.testing.assert_array_equal(base, [0, 0])
        np.testing.assert_array_equal(jacobian[0], np.arange(16))
        bad = np.tile(codes()[0] - codes()[1], (3, 1))
        self.assertFalse(qualify_slopes(bad, geometry(codes()))["passed"])
        self.assertTrue(qualify_slopes(jacobian[:1], geometry(codes()))["passed"])

    def test_orthogonal_ridge_matches_explicit_normal_equation(self):
        rng = np.random.default_rng(497)
        directions = rng.standard_normal((10, 3, 16))
        features = rng.standard_normal((10, 16))
        a, b = design(directions, features)
        weights, check = ridge(directions, features)
        self.assertLess(check["residual"], 1e-8)
        self.assertEqual(weights.shape, (16, 16))
        v = weights.ravel()
        np.testing.assert_allclose(a.T @ (a @ v - b) / 10 + 0.01 * v, 0, atol=1e-10)
        np.testing.assert_allclose(
            (a @ v).reshape(-1, 3)[:, 0],
            ((features @ weights.T) * directions[:, 0]).sum(1)
            / np.sqrt(np.mean((directions[:, 0] ** 2).sum(1))),
        )

    def test_shuffle_never_changes_target_or_code_order(self):
        pairs = np.array([[i % 2, 2 + i] for i in range(5)])
        shuffled = shuffled_rows(pairs)
        self.assertEqual(sum(p[0] != q[0] for p, q in zip(pairs, shuffled, strict=True)), 2)
        np.testing.assert_array_equal(np.sort(shuffled), np.sort(pairs))
        np.testing.assert_array_equal(shuffled_rows(pairs), shuffled)

    def test_nonlinear_must_beat_both_not_equal_them(self):
        self.assertTrue(nonlinear([[0.1, 0.2, -0.1], [-0.1, 0, 0]])["passed"])
        for rows in ([[0, 0.1, 0.1]], [[0.3, 0.2, 0]], [[0, 1e-7, 0]]):
            self.assertFalse(nonlinear(rows)["passed"])
        self.assertRaises(ValueError, nonlinear, [[0, np.nan, 0]])


class OffsetTeacherTests(unittest.TestCase):
    def test_teacher_includes_stop_and_shifts_from_last_prompt_row(self):
        from contextlib import nullcontext
        from scripts.reasoning_gain_apple import _teacher

        class Toy:
            _decoder = SimpleNamespace(text=None, classifier=None)

            def lease(self, code):
                return nullcontext(SimpleNamespace(advance=lambda ids: self._decoder.advance(ids, None, None)))

        def backbone(ids, cache, input_embeddings):
            np.testing.assert_array_equal(ids, [[55, 56, 57, 12, 45]])
            states = np.zeros((1, 5, 1024), np.float16)
            states[0, :, 0] = np.arange(5)
            return states

        def head(states):
            np.testing.assert_array_equal(states[:, 0], [2, 3, 4])
            result = np.zeros((3, 248320), np.float16)
            result[np.arange(3), [12, 45, 248046]] = [2, 3, 4]
            return result

        mx = SimpleNamespace(
            array=np.array, int32=np.int32, float16=np.float16, float32=np.float32,
            all=np.all, max=np.max, eval=lambda *args: None, take_along_axis=np.take_along_axis,
            isfinite=np.isfinite, logsumexp=lambda z, axis: np.log(np.exp(z).sum(axis=axis)),
        )
        generator = Toy()
        generator._decoder = SimpleNamespace(text=None, classifier=head, backbone=backbone)
        result = _teacher(mx, generator, 1, [55, 56, 57], [12, 45, 248046], lambda: None)
        np.testing.assert_allclose(result, -np.log1p(248319 * np.exp(-np.arange(2, 5))), atol=2e-6)

    def test_rejects_label_injection_and_checks_swap_hard_code(self):
        from scripts.reasoning_gain_apple import conditions

        state, x, y, ticks, _, _ = fitted()
        query = {"id": "opaque", "prompt": [1], "cap": 40, "x": x[:2], "y": y[:2], "ticks": ticks[:2]}
        self.assertRaises(ValueError, conditions, query | {"target": 0}, state)
        rows, _ = conditions(query, state)
        for i in (0, 1):
            self.assertEqual(rows[i]["swap"].code, rows[i]["hard"])
            np.testing.assert_array_equal(rows[i]["swap"].delta, rows[1 - i]["gain"].delta)
