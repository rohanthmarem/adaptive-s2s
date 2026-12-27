import unittest

import numpy as np

from adaptive_s2s.utterance_tokens import ProductVocabulary, equal_time_slots


class EndOfUtteranceTests(unittest.TestCase):
    def test_slot_edges_share_only_intersecting_ticks(self):
        values = np.arange(5, dtype="f")[:, None]
        result = equal_time_slots(values, np.array([3, 2]), 2)
        np.testing.assert_allclose(result[:, :, 0], [[1/3, 5/3], [3, 4]], atol=1e-6)
        self.assertEqual(result.dtype, np.float32)

    def test_mass_and_rows_are_preserved_when_clips_are_short(self):
        x = np.random.default_rng(11).normal(size=(14, 2)).astype("f")
        chunks = equal_time_slots(x, np.array([1, 10, 3]), 8)
        self.assertEqual(chunks.shape, (3, 8, 2))
        np.testing.assert_allclose(chunks[0], np.repeat(x[:1], 8, axis=0))
        np.testing.assert_allclose(chunks[1].mean(0), x[1:-3].mean(0), atol=1e-6)
        np.testing.assert_allclose(chunks[2].mean(0), x[-3:].mean(0), atol=1e-6)
        joined = equal_time_slots(x, np.array([5, 9]), 1)
        np.testing.assert_allclose(joined[0, 0], x[:5].mean(0), atol=1e-6)

    def test_temporal_reversal_holds_for_uneven_boundaries(self):
        x = np.arange(114, dtype=np.float32).reshape(19, 6)
        a = equal_time_slots(x, np.array([8, 11]), 5)
        b = equal_time_slots(x[::-1], np.array([11, 8]), 5)
        np.testing.assert_allclose(a, b[::-1, ::-1], atol=1e-5)

    def test_malformed_boundaries_are_rejected(self):
        for lengths in [[], [2, 4], [1.5, 3.5], [0, 5], [6, -1], [[5]]]:
            with self.assertRaises(ValueError):
                equal_time_slots(np.zeros((5, 3)), np.array(lengths), 4)
        with self.assertRaises(ValueError):
            equal_time_slots(np.full((7, 2), np.nan), np.array([7]), 4)
        with self.assertRaises(ValueError):
            equal_time_slots(np.zeros((4, 3)), np.array([4]), 0)


class ProductVocabularyTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(30)
        self.train = rng.standard_normal((20, 8, 12)).astype("f")
        self.train[..., 0] = 3
        self.test = rng.standard_normal((8, 8, 12)).astype("f")
        self.fit = dict(blocks=3, centers=8, iterations=6, seed=5)

    def test_uses_no_target_statistics_and_emits_bytes(self):
        model = ProductVocabulary.fit(self.train, **self.fit)
        codes = model.encode(self.test)
        self.assertEqual(codes.nbytes, 8 * 8 * 3)
        self.assertEqual(codes.dtype, np.uint8)
        self.assertLess(codes.max(), 8)
        np.testing.assert_array_equal(codes[:1], model.encode(self.test[:1]))
        np.testing.assert_allclose(model.decode(codes)[..., 0], 3)
        restored = ProductVocabulary(**model.state())
        np.testing.assert_array_equal(restored.encode(self.test), codes)
        second = ProductVocabulary.fit(self.train, **self.fit)
        np.testing.assert_array_equal(second.encode(self.test), codes)
        self.assertLess(np.square(model.decode(codes) - self.test)[..., 1:].mean(), 1)

    def test_embedded_ids_match_dequantize_then_project(self):
        pq = ProductVocabulary.fit(self.train, **self.fit)
        rng = np.random.default_rng(406)
        weight = rng.normal(size=(67, 12)).astype("f")
        bias = rng.normal(size=(67,)).astype("f")
        ids = pq.encode(self.test)
        tables = pq.tables(weight, bias)
        self.assertEqual(tables.shape, (3, 8, 67))
        actual = tables[np.arange(3), ids].sum(-2)
        expected = pq.decode(ids) @ weight.T + bias
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=4e-6)

    def test_duplicated_vectors_keep_valid_codebooks(self):
        pq = ProductVocabulary.fit(np.ones_like(self.train) * 42, **self.fit)
        np.testing.assert_array_equal(pq.decode(pq.encode(self.train)), 42)
        with self.assertRaises(ValueError):
            pq.decode(np.zeros((3, 2), np.uint8))
        with self.assertRaises(ValueError):
            pq.decode(np.zeros((3, 3), float))
        with self.assertRaises(ValueError):
            pq.decode(np.repeat(np.uint8(255), 3))
        with self.assertRaises(ValueError):
            pq.encode(np.ones((3, 13)))
        with self.assertRaises(ValueError):
            pq.encode(np.full((3, 12), np.inf))

    def test_invalid_quantizers_fail_before_use(self):
        for change in [{"centers":257},{"blocks":5},{"iterations":0},{"blocks":0}]:
            with self.assertRaises(ValueError):
                ProductVocabulary.fit(self.train, **{**self.fit, **change})
        pq = ProductVocabulary.fit(self.train, **self.fit)
        with self.assertRaises(ValueError):
            ProductVocabulary(**{**pq.state(), "permutation": np.zeros(12, int)})
