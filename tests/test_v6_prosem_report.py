import unittest

import numpy as np

from scripts import v6_prosem_report as report
from scripts.v6_prosem_metrics import Panel


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.keys = np.array(["a", "b", "c", "d", "e"])
        self.panel = Panel(
            np.array([0, 1, 2, 1, 2]),
            np.array(["u", "u", "u", "v", "v"]),
            np.array(["p", "p", "p", "q", "q"]),
            np.array([4, 8, 12, 8, 8]),
        )
        self.logits = np.eye(7, dtype="f")[self.panel.y]

    def test_independent_count_agrees_on_exact_near_and_reverse_ties(self):
        logits = self.logits.copy()
        logits[1] = logits[2]
        logits[[3, 4]] = logits[[4, 3]]
        scores = report.audited(self.keys, self.panel, logits)
        self.assertEqual(scores["exchange"], 1)
        self.assertEqual(scores["both"], 1)
        self.assertEqual(scores["within_tick"]["n"], 3)
        self.assertEqual(scores["wh_yn"]["ordered"], .25)

    def test_receipt_rejects_leaked_or_reordered_rows(self):
        data = {"keys": self.keys, "logits": self.logits}
        np.testing.assert_array_equal(report.verify_logits(data, self.keys), self.logits)
        for patch in [
            {"target": self.panel.y},
            {"keys": self.keys[::-1]},
            {"logits": np.tile(np.nan, (5, 7)).astype("f")},
            {"logits": self.logits[:, :4]},
        ]:
            with self.assertRaises(ValueError):
                report.verify_logits({**data, **patch}, self.keys)
