import unittest

from scripts.reasoning_direct_store import read
from scripts.reasoning_styletalk_pilot import PLAN, parts, pilot_keys
from scripts.reasoning_styletalk_stage import enforce, window


class TestPilot(unittest.TestCase):
    def test_tails(self):
        for n in (1, 2, 12, 83):
            for tail in (0, 1, 319, 320, 640, 1279):
                self.assertEqual(parts(n * 1280 + tail), (n, tail))
        with self.assertRaises(ValueError):
            parts(1279)

    def test_identity(self):
        rec = {str(i): {"sha256": str(i), "frames": 1280} for i in range(34)}
        rec["0"]["sha256"] = "1"
        keys = pilot_keys(rec)
        self.assertEqual(keys, pilot_keys(dict(reversed(list(rec.items())))))
        self.assertEqual(set(keys), set(map(str, range(2, 34))))
        rec["2"]["frames"] = 1
        with self.assertRaises(ValueError):
            pilot_keys(rec)

    def test_guard(self):
        limits = read(PLAN)["schema"]
        start, stop = window(limits)
        self.assertEqual(stop - start, 120)
        for key, cap in (("small", 1100), ("wide", 2200)):
            self.assertEqual(limits["caps"][key], cap)
            limits["combined_mib"] = cap
            enforce(limits, start, True, 9.8, 1, 0, 0, cap)
            enforce(limits, start, False, 8.8, 1, 0, 0, cap)
            for idx, value in [(0, stop), (2, 9.79), (3, 2), (4, .001), (5, 1), (6, cap + 1)]:
                args = [start, True, 9.8, 1, 0, 0, cap]
                args[idx] = value
                with self.assertRaises(ValueError):
                    enforce(limits, *args)
