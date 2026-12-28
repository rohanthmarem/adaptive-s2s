import copy
import unittest

from scripts import v6_reply_stream_score as score


def sample():
    return [
        {
            "index": i,
            "mode": mode,
            "tokens": [6, 3],
            "first_s": 0.05,
            "cpu_s": 0.4,
            "full_s": 0.23,
            "limited": False,
            "speakable": True,
            "prompt_sha": "f" * 64,
            "features_sha": "0" * 64 if mode == "audio" else None,
            "slots": 5 if mode == "audio" else 0,
            "slot_error": 0.00003 if mode == "audio" else 0,
            "prompt_length": 80,
        }
        for i, mode in score.bench.schedule()
    ]


class Readout(unittest.TestCase):
    def test_one_token_change_invalidates_exactness(self):
        baseline = sample()
        current = sample()
        current[3]["tokens"] = [6, 5, 3]
        current[4]["tokens"] = [5, 3]
        stats = score.comparison(baseline, current)
        self.assertEqual(stats["audio"]["first_exact"], 49)
        self.assertEqual(stats["audio"]["exact"], 48)
        self.assertEqual(stats["audio"]["full_speedups"], 0)
        self.assertEqual(stats["text"]["exact"], 10)
        self.assertFalse(stats["exact"])

    def test_sample_validation(self):
        rows = sample()
        score.valid_rows(rows, [3, 8])
        for key, value in (
            ("mode", "audio"),
            ("tokens", [3, 6, 3]),
            ("limited", True),
            ("index", 1),
            ("features_sha", "e" * 64),
            ("first_s", float("nan")),
            ("slot_error", 0.001),
            ("slots", 2),
        ):
            altered = copy.deepcopy(rows)
            altered[-1][key] = value
            with self.assertRaises(ValueError):
                score.valid_rows(altered, [3, 8])
        with self.assertRaises(ValueError):
            score.valid_rows(rows[:-1], [3, 8])

    def test_changed_features_invalidate_timing_comparison(self):
        a = sample()
        b = sample()
        b[3]["features_sha"] = "b" * 64
        with self.assertRaises(ValueError):
            score.comparison(a, b)
