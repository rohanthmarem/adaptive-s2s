import math
import unittest

import numpy as np
import torch

from inkling_duplex.delivery_guidance import Guidance, distribution, shifted


class Backend:
    @staticmethod
    def eval(*items):
        return None

    def __getattr__(self, name):
        return getattr(np, name)


class Toy:
    def __init__(self):
        self.text = self
        self.steps = []
        self.caches = []
        self.have_error = False

    def prefix(self, tokens, pad, bridge=None, slots=None):
        return tokens.numpy(), None if bridge is None else np.full(
            (*tokens.shape, 3), int(slots.argmax())
        )

    def make_cache(self):
        self.caches.append([])
        return self.caches[-1]

    def generate(self, tokens, pad, stops, limit):
        return [2, 3][:limit], 0.0, 0.007

    def advance(self, ids, cache, embeddings=None):
        cache.append(ids.tolist())
        self.steps.append((ids, embeddings))
        if len(cache) == 1:
            if len(ids) == 1:
                return np.array([[1.0, 1.2, 2.0, -3.0]])
            return np.array(
                [
                    [200.0, 203.0, 200.0, 215.0 if self.have_error is False else np.nan],
                    [0.0, -3.0, 1.0, 15.0],
                ]
            )
        return np.tile([0.0, 0.0, 0.0, 10.0], (len(ids), 1))


class TestPrecision(unittest.TestCase):
    def test_changes_only_likely_words(self):
        cfg = Guidance(floor=0.05, clip_nats=1.75)
        base = np.array([[0, -1, -3.1, -2.98, -2]], np.float16)
        pair = np.array([[4.0, 3.0, 4.0, 4.0, 2.0], [8.0, 0.0, 0.0, 3.0, 2.0]], np.float16)
        scores, ok = distribution(base, pair, cfg, np)
        self.assertTrue(ok)
        self.assertFalse(np.isfinite(scores[2]))
        self.assertTrue(np.isfinite(scores[3]))
        a = torch.tensor(pair).double().log_softmax(1)
        expected = (a[0] - a[1]).clamp(-1.75, 1.75) + torch.tensor(base[0])
        expected[2] = -math.inf
        np.testing.assert_allclose(scores, expected.numpy(), atol=2e-6, rtol=0)
        self.assertEqual(scores.argmax(), 1)
        centered, ok = distribution(base, pair + np.array([[2059.0], [-116.0]]), cfg, np)
        np.testing.assert_array_equal(scores, centered)

    def test_identical_branches_restore_the_prior(self):
        base = np.array([[0.02, 0.03, 0.09]], np.float16)
        pair = np.array([[12.0, 103.0, 70.0]] * 2)
        scores, ok = distribution(base, pair, Guidance(), np)
        self.assertTrue(ok)
        self.assertEqual(base.argmax(), scores.argmax())
        for malformed in [base, np.zeros((2, 4)), np.zeros(2)]:
            with self.assertRaises(ValueError):
                distribution(base, malformed, Guidance(), np)

    def test_bounds(self):
        for kwargs in (
            {"floor": 0},
            {"floor": 1.1},
            {"gain": -1},
            {"clip_nats": 0},
            {"clip_nats": np.nan},
            {"gain": False},
            {"floor": np.inf},
        ):
            with self.assertRaises(ValueError):
                Guidance(**kwargs)

    def run_example(self, model, hear=2, limit=4, gain=1):
        q = torch.eye(5)
        return shifted(
            model,
            torch.tensor([[5, 6]]),
            torch.tensor([[1, 2, 3]]),
            99,
            [3],
            limit,
            1,
            q[[hear]],
            q[[0]],
            Guidance(gain=gain),
            backend=Backend(),
        )

    def test_no_reference_tokens_enter_the_step(self):
        m = Toy()
        tokens, start, wall = self.run_example(m)
        self.assertEqual(tokens, [1, 3])
        self.assertEqual(m.caches, [[[[5, 6]], [[1]]], [[[1, 2, 3], [1, 2, 3]], [[1], [1]]]])
        self.assertEqual(m.steps[1][1][:, 0, 0].tolist(), [2, 0])
        self.assertGreaterEqual(wall, start)
        self.assertEqual(self.run_example(Toy(), limit=1)[0], [1])
        for i, gain in ((0, 1), (1, 0)):
            m = Toy()
            self.assertEqual(self.run_example(m, i, gain=gain)[0], [2, 3])
            self.assertFalse(m.caches)
        m = Toy()
        m.have_error = True
        with self.assertRaises(FloatingPointError):
            self.run_example(m)
