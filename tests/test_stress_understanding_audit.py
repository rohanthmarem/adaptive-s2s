import json
import unittest
from itertools import product

from scripts.stress_understanding_audit import audit, credit, exact_swap
from scripts.stress_understanding_lm import EXPERIMENTS
from scripts.stress_understanding_source import WORK


class ReproductionTests(unittest.TestCase):
    def test_exact_swap_matches_direct_enumeration(self):
        for values in ([2, -2, 2, 0], [1, 1, 1, -2, 1], [2, 2, -1, 0, 1, 0], []):
            signs = list(product((-1, 1), repeat=len(values)))
            totals = [sum(v * s for v, s in zip(values, sign, strict=True)) for sign in signs]
            expected = sum(abs(n) >= abs(sum(values)) for n in totals) / len(totals)
            self.assertEqual(exact_swap(values), expected)

    def test_robust_credit(self):
        self.assertEqual(credit(None, None, 1), 0.5)
        self.assertEqual(credit(1, 0, 0), 0)
        self.assertEqual(credit(0, 1, 0), 1)
        with self.assertRaises(ValueError):
            credit(0, 0, 0)

    @unittest.skipUnless(
        all((WORK / (name + ".jsonl")).exists() for name in ("v6_raw", "v6_aligned", "v6_realigned")),
        "Optional frozen acoustic views unavailable",
    )
    def test_independent_public_api_reproduces_locked_readout(self):
        self.assertEqual(audit(), json.loads((EXPERIMENTS / "stress_check.json").read_text()))
