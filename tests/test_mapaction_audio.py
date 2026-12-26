import unittest

import numpy as np

from scripts.mapaction_audio import pca, sequence_features


class TemporalChecks(unittest.TestCase):
    def test_each_move_has_independent_order_and_scale(self):
        rng = np.random.default_rng(0)
        n = np.arange(1, 41)
        values = rng.normal(size=(n.sum(), 5)).astype("f")
        normal = sequence_features(values, n)
        pieces = np.split(values, n.cumsum()[:-1])
        reverse = sequence_features(np.concatenate([x[::-1] for x in pieces]), n)
        np.testing.assert_allclose(reverse, normal * np.array([1, 1, -1, 1, -1])[None, :, None], atol=2e-6)
        for i, x in enumerate(pieces):
            np.testing.assert_allclose(normal[i, 0], x.mean(0), atol=2e-6)
            np.testing.assert_allclose(normal[i, 1], x.std(0), atol=2e-6)
        np.testing.assert_array_equal(normal[0, 1:], 0)
        np.testing.assert_array_equal(normal[1, 3], 0)

    def test_orthogonal_trajectory_separates_flat_rising_and_curved(self):
        x = np.arange(-3, 4, dtype="f")
        values = np.column_stack((np.ones_like(x), x, x**2))
        only = sequence_features(values, np.array([7]))[0]
        np.testing.assert_allclose(only[2], [0, x.std(), 0], atol=1e-6)
        np.testing.assert_allclose(only[3], [0, 0, (x**2).std()], atol=1e-6)
        self.assertGreater(only[4, 1], 0)

    def test_coarse_tail_belongs_to_original_move(self):
        x = np.arange(13, dtype="f")[:, None]
        result = sequence_features(x, np.array([3, 4, 6]), stride=4)
        np.testing.assert_allclose(result[:, 0, 0], [1, 4.5, 10])
        np.testing.assert_allclose(result[:, 4, 0], [0, 0, 3])
        with self.assertRaises(ValueError):
            sequence_features(x, np.array([8, 4]))
        with self.assertRaises(ValueError):
            sequence_features(np.array([[np.nan]]), np.array([1]))

    def test_projection_normalizes_only_the_covariance_supplied(self):
        rng = np.random.default_rng(3)
        values = rng.normal(size=(200, 8)) * np.arange(1, 9) + 3
        center, transform, ratio = pca(len(values), values.sum(0), values.T @ values, 4)
        z = (values - center) @ transform
        np.testing.assert_allclose(z.mean(0), 0, atol=1e-6)
        np.testing.assert_allclose(z.T @ z / len(z), np.eye(4), atol=1e-6)
        self.assertGreater(ratio, 0.5)
        self.assertLess(ratio, 1)
