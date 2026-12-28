import unittest

import numpy as np

from adaptive_s2s.logit_shift import calibration_rows, corrections, domain_anchor


class ShiftTests(unittest.TestCase):
    def setUp(self):
        self.actors = np.repeat(np.arange(4), [67, 70, 74, 65])
        self.rng = np.random.default_rng(36)
        self.other = self.rng.normal(size=(87, 7))
        self.logits = self.rng.normal(size=(len(self.actors), 7))
        self.rows = calibration_rows(self.actors, len(self.other), 12, 1997)

    def test_inverse_size_and_leave_actor_out(self):
        self.assertEqual(self.rows.mixed.shape, (4, 12, 64))
        again = calibration_rows(self.actors, len(self.other), 12, 1997)
        for group, rerun in zip(self.rows, again, strict=True):
            np.testing.assert_array_equal(group, rerun)
            self.assertTrue(np.all(np.diff(np.sort(group, axis=-1), axis=-1) > 0))
        for actor in range(4):
            for group in (self.rows.mixed, self.rows.single):
                self.assertFalse(np.any(self.actors[group[actor]] == actor))
            self.assertTrue((np.ptp(self.actors[self.rows.single[actor]], axis=1) == 0).all())
        self.assertLess(self.rows.foreign.max(), len(self.other))

    def test_group_balanced_anchor(self):
        v = np.asarray([[1.0] * 7, [3.0] * 7, [9.0] * 7])
        np.testing.assert_allclose(domain_anchor([v[:2], v[2:]]), 5.5)
        for bad in ([], [v[:0]], [v[:, 1:]], [v * np.nan]):
            with self.assertRaises(ValueError):
                domain_anchor(bad)

    def test_no_effect_of_query_rows_or_foreign_except_control(self):
        anchor = self.logits.mean(0)
        a = corrections(self.logits, self.other, anchor, self.rows, self.actors)
        shifted = self.logits.copy()
        shifted[self.actors == 0] += 7
        b = corrections(shifted, self.other + 3, anchor, self.rows, self.actors)
        for name, block in a.items():
            self.assertEqual(block.shape, (4, 12, 7))
            if name != "foreign":
                np.testing.assert_array_equal(block[0], b[name][0])
        np.testing.assert_allclose(b["foreign"] - a["foreign"], -3)
        self.assertTrue(np.all(a["none"] == 0))
        for n in (4, 16, 64):
            corrected = self.logits[self.rows.mixed[:, :, :n]].mean(2) + a["n" + str(n)]
            np.testing.assert_allclose(
                corrected, np.broadcast_to(anchor, corrected.shape), atol=1e-13
            )
        np.testing.assert_allclose(a["n64_zero"], a["n64"] - anchor, atol=1e-13)

    def test_constant_shift_recovers_source(self):
        anchor = self.rng.normal(size=7)
        target = anchor + self.rng.normal(size=7)
        scores = np.tile(target, (len(self.actors), 1))
        delta = corrections(scores, self.other, anchor, self.rows, self.actors)["n64"]
        np.testing.assert_allclose(target + delta, np.broadcast_to(anchor, delta.shape), atol=1e-12)

    def test_reject_unrepresentative_or_contaminated_pools(self):
        for ids, n, d in (
            (self.actors, 63, 1),
            (self.actors, 70, 0),
            (self.actors[:90], 64, 1),
            (np.ones(74, int), 70, 2),
            (self.actors + 1, 70, 2),
        ):
            with self.assertRaises(ValueError):
                calibration_rows(ids, n, d, 1)
        for field in self.rows._fields:
            copy = getattr(self.rows, field).copy()
            copy[0, 0, 0] = -1 if field == "foreign" else 1
            bad = self.rows._replace(**{field: copy})
            with self.assertRaises(ValueError):
                corrections(self.logits, self.other, np.zeros(7), bad, self.actors)
        broken = self.logits.copy()
        broken[0, 2] = np.inf
        with self.assertRaises(ValueError):
            corrections(broken, self.other, np.zeros(7), self.rows, self.actors)
