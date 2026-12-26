import unittest

import numpy as np
from scipy.sparse import csr_matrix

from scripts.mapaction_model import DIM, derivatives, margins, objective, predict


class JointGradients(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(17)
        self.labels = np.array([[0, 0, 1], [1, 2, 0], [2, 5, -1], [2, 7, 0]])
        self.z = self.rng.normal(size=(6, DIM))

    def test_loss_matches_finite_differences(self):
        for joint in (True, False):
            _, gradient = objective(self.z, self.labels, joint)
            for index in np.ndindex(self.z.shape):
                delta = np.zeros_like(self.z)
                delta[index] = 1e-5
                estimate = (
                    objective(self.z + delta, self.labels, joint)[0]
                    - objective(self.z - delta, self.labels, joint)[0]
                ) / 2e-5
                self.assertAlmostEqual(gradient[index], estimate, places=7)
            self.assertEqual(gradient[2, 17], 0)
            if joint:
                self.assertLess(gradient[4, 16], 0)
                self.assertGreater(gradient[5, 16], 0)
            else:
                np.testing.assert_array_equal(gradient[:, 3:17], 0)

    def test_hidden_gradient_with_sparse_text_and_pairs(self):
        state = [self.rng.normal(size=shape) for shape in ((3, 4), (5, 4), (4,), (4, DIM), (DIM,))]
        dense = self.rng.normal(size=(6, 3))
        sparse = csr_matrix(self.rng.normal(size=(6, 5)))
        loss, grads = derivatives(state, dense, sparse, self.labels, 1, True)

        def evaluate():
            return objective(predict(state, dense, sparse), self.labels, True)[0]

        self.assertAlmostEqual(loss, evaluate())
        for w, grad in zip(state, grads, strict=True):
            direction = self.rng.normal(size=w.shape)
            w += direction * 1e-5
            a = evaluate()
            w -= direction * 2e-5
            b = evaluate()
            w += direction * 1e-5
            self.assertAlmostEqual((a - b) / 2e-5, float((grad * direction).sum()), places=6)

    def test_reply_is_only_a_training_target(self):
        a = margins(self.z, True)
        self.z[:, 17] += 43
        b = margins(self.z, True)
        np.testing.assert_array_equal(a[:, :2], b[:, :2])
        np.testing.assert_allclose(b[:, 2] - a[:, 2], 43)
        self.assertTrue(np.isfinite(margins(self.z * 1000, True)).all())
