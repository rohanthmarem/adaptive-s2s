import unittest

from scripts.stress_understanding_epd_audit import decision, latency, transfer
from scripts.stress_understanding_source import matched


class AuditTests(unittest.TestCase):
    def test_transfer_uses_only_opposing_pairs(self):
        cases = []
        for subject in ("Mina", "Riley"):
            cases.extend(
                matched(
                    f"{subject} found a red key", ("but lost a green key", "but lost a red bag"), ((3,), (4,))
                )
            )
        cases.append(next(matched("Someone sent mail", ("someone else", "something else"), ((0,), (2,)))))
        stats = transfer(cases)
        self.assertEqual(stats["n"], 4)
        self.assertEqual(stats["both_right"], 2)
        self.assertEqual(stats["gain"]["clusters"], 2)

    def test_latency_rechecks_every_archived_choice(self):
        words = ("I", "send", "red", "keys")
        options = ("but no blue keys", "yet no red pens")
        codes = (9, 10, 200, 140)
        chosen = decision(words, options, codes)
        self.assertEqual(chosen, 0)
        self.assertEqual(latency([(words, options, codes, 0)], 3)["n"], 3)
        with self.assertRaises(ValueError):
            latency([(words, options, codes, 1)], 3)
