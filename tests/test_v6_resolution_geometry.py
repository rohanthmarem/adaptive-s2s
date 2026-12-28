import unittest
from itertools import product

import numpy as np

from scripts import v6_resolution_geometry as diagnostic


class Geometry(unittest.TestCase):
    def test_pooling_takes_only_unpadded_ticks(self):
        frames = np.random.default_rng(26).normal(size=(64, 19)).astype(np.float16)
        lengths = np.array([3, 27, 34])
        expected = np.add.reduceat(frames, [0, 3, 30], axis=0, dtype=np.float64) / lengths[:, None]
        np.testing.assert_array_equal(diagnostic.reduce_ticks(frames, lengths), expected)
        with self.assertRaises(ValueError):
            diagnostic.reduce_ticks(frames, np.array([1, 63, 0]))

    def test_additive_and_interaction_energy(self):
        s, t, y = np.indices((2, 4, 2))
        a, b, c = s * 2.0 - 1, ((t % 2) * 2.0 - 1), y * 2.0 - 1
        x = np.stack((a, 3 * c, 2 * a * b, 4 * a * b * c), axis=-1)
        ratio = diagnostic.decompose(x + 33)
        self.assertAlmostEqual(ratio["actor"], 1 / 30)
        self.assertAlmostEqual(ratio["emotion"], 9 / 30)
        self.assertAlmostEqual(ratio["actor_line"], 4 / 30)
        self.assertAlmostEqual(ratio["residual"], 16 / 30)
        self.assertAlmostEqual(sum(ratio.values()), 1)
        with self.assertRaises(ValueError):
            diagnostic.decompose(np.zeros_like(x))

    def test_missing_sentence_and_duplicate_takes(self):
        rows = [(*row, "") for row in product(range(1, 7), range(1, 21), range(5))]
        rows = rows[:-1]
        rows.pop(5)
        rows.append((1, 1, 0, "b"))
        level = diagnostic.grid(rows)
        self.assertEqual(len(level), 18)
        table = diagnostic.crossed(np.arange(len(rows))[:, None].astype(float), level)
        self.assertEqual(table.shape, (6, 18, 5, 1))
        self.assertEqual(table[0, 0, 0, 0], (len(rows) - 1) / 2)

    def test_causal_reference_is_independent_of_categories_and_utterance(self):
        rows = [(*row, "") for row in product(range(1, 7), range(1, 6), range(5))]
        h = diagnostic.history(rows)
        expected = diagnostic.history([(s, t, 4 - y, u) for s, t, y, u in rows])
        np.testing.assert_array_equal(h, expected)
        self.assertEqual(h.shape, (32, 150, 8))
        people, lines = [np.asarray([r[i] for r in rows]) for i in range(2)]
        valid = h.min(axis=-1) >= 0
        rep, idx = np.where(valid)
        k = h[rep, idx]
        self.assertTrue(np.all(people[k] == people[idx, None]))
        self.assertTrue(np.all(lines[k] != lines[idx, None]))
        self.assertTrue(np.all(np.diff(np.sort(k, axis=1), axis=1) > 0))
        self.assertTrue(np.all(valid.sum(axis=-1) <= (25 - 8) * 6))
        for draw in range(32):
            for a, b in zip(*np.where(h[draw] >= 0), strict=True):
                self.assertNotIn(a, h[draw, h[draw, a, b]])

    def test_score_alignment_and_balanced_offset(self):
        n = 10
        data = np.eye(5)[np.arange(n) % 5] * 2
        bias = np.array([10, -1, 0, -1, 2])
        scores = (data + bias)[None, :, :]
        indices = np.tile([2, 3, 4, 0, 1], (2, n, 1))
        labels = np.arange(n) % 5
        result = diagnostic.decisions(scores, indices)
        self.assertTrue(np.all(result["reference"] == labels))
        self.assertTrue(np.all(result["raw"] == 0))
        self.assertTrue(np.all(result["repeat"][:, :, labels == 2] == 0))

    def test_uniform_offset_does_not_affect_contrast(self):
        p = np.array([0.2, 0.3, 0.1, 0.2, 0.2])
        np.testing.assert_allclose(diagnostic.center(p), np.log(p) - np.log(p).mean())
        with self.assertRaises(ValueError):
            diagnostic.center(np.array([1.0, -1.0, 0.1, 0.1, 0.8]))
