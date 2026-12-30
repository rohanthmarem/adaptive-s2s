import unittest

import numpy as np

from scripts import policy_sina_readout as reader


class LinearReferenceTests(unittest.TestCase):
    def test_precomputed_predictions_match_direct_linear_fits(self):
        from sklearn.svm import SVC, SVR

        train = np.array([
            [0, 3, 1], [1, 3, 1], [3, 3, -2], [-2, 3, 2], [2, 3, -1], [1, 3, 0],
        ], dtype=np.float64)
        y = np.array([0.0, 0.5, 1.1, -0.8, -0.1, -0.5])
        held = np.array([[0.1, -300, 4], [-3, 3, 0], [1.5, 300, -2]], dtype=np.float64)
        fit_mean = train.mean(axis=0)
        fit_sd = np.array([train[:, 0].std(), 1, train[:, 2].std()])
        x, z = (train - fit_mean) / fit_sd, (held - fit_mean) / fit_sd
        expansion = [0, 1, 2, 3, 4, 5, 1, 2]
        direct_scores = SVR(C=0.1, kernel="linear", epsilon=0.1).fit(x, y).predict(z)
        direct_classes = SVC(C=1.0, kernel="linear").fit(x[expansion], y[expansion] > 0).predict(z)
        scores, classes = next(reader.predict(train, y, held, [0.1], [1.0]))
        np.testing.assert_allclose(scores, direct_scores, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(classes, direct_classes)

    def test_shift_is_a_permutation_even_when_nonadjacent_cells_have_repeats(self):
        rows = [
            {"speaker": p, "sentence": s} for p, s in
            (("a", 1), ("a", 2), ("a", 1), ("b", 1), ("a", 2), ("a", 2), ("b", 2), ("b", 1))
        ]
        shifted = reader.shift(rows)
        self.assertEqual(shifted.tolist(), [2, 5, 0, 7, 1, 4, 6, 3])
        self.assertEqual(sorted(shifted), list(range(len(rows))))
        self.assertEqual([rows[i] for i in shifted], rows)
