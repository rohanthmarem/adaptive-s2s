from __future__ import annotations

import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from decode_encoder_report import FROZEN, LOCK, contrast, organize, read


def trace(case, duration, cpu):
    return {
        "meeting": case["meeting"],
        "tick": case["tick"],
        "wall_us": duration,
        "cpu_us": cpu,
        "encoder_us": duration // 2,
        "search_us": duration // 4,
        "alignment_us": duration // 8,
        "passes": 1,
        "word_count": 5,
        "lateness_us": [1] * (duration // 32000),
        "recognition_sha256": case.get("recognition_sha256", "f" * 64),
    }


def fixture(spec):
    packets = []
    for index, block in enumerate(spec["blocks"]):
        for order, n in enumerate(block["order"]):
            packets.append(
                {
                    "index": index * 3 + order,
                    "threads": n,
                    "protocol_sha256": LOCK,
                    "compute_type": "int8_float32",
                    "warmup": trace(spec["warmup"], 510000, 490000),
                    "rows": [
                        trace(r, 510000 if n == 1 else 340000, 490000 if n != 4 else 730000)
                        for r in block["cases"]
                    ],
                    "resources": {"peak_mib": 490, "elapsed_s": 7.1, "swap_growth_mib": 0},
                }
            )
    return packets


class TestThreadStudy(unittest.TestCase):
    def setUp(self):
        self.spec = read(FROZEN)
        self.spec["uncertainty"]["replicates"] = 20
        self.packets = fixture(self.spec)
        self.arms = organize(self.spec, self.packets)

    def compare(self, threads):
        return contrast(self.arms[1], self.arms[threads], self.spec)

    def test_same_latency_different_cpu_decision(self):
        self.assertTrue(self.compare(2)["pass"])
        cost = self.compare(4)
        self.assertFalse(cost["gate"]["cpu"])
        self.assertFalse(cost["pass"])
        self.assertEqual(cost["paired_gain_ms"]["p50"], 170)
        self.assertEqual(cost["observed"]["n"], 30)

    def test_repeats_are_for_parity_only(self):
        repeated = self.arms[2][-1]
        repeated["wall_us"] = 1_000_000
        repeated["parity"] = False
        measured = self.compare(2)
        self.assertEqual(measured["paired_faster"], 30)
        self.assertFalse(measured["pass"])
        self.assertEqual(measured["total_exact_vs_archive"], 31)

    def test_a_faster_but_stale_or_changed_result_is_charged_and_rejected(self):
        self.arms[2][0]["parity"] = False
        result = self.compare(2)
        self.assertEqual(result["observed"]["cpu_s"], 14.7)
        self.assertFalse(result["gate"]["all_text_and_word_times_exact"])

    def test_mismatches_in_reference_block_all_suggestions(self):
        self.arms[1][3]["parity"] = False
        self.assertFalse(self.compare(2)["pass"])

    def test_scheduler_deadline_failure(self):
        self.arms[2][0]["lateness_us"][0] = 32000
        self.assertFalse(self.compare(2)["gate"]["timer_misses"])
        for row in self.arms[2]:
            row["lateness_us"][0] = 7000
        self.assertFalse(self.compare(2)["gate"]["timer_p95"])

    def test_marginal_tail_beats_median_only_rule(self):
        for r in self.arms[2][:4]:
            r["wall_us"] = 600000
        result = self.compare(2)
        self.assertTrue(result["gate"]["median_gain"])
        self.assertFalse(result["gate"]["tail"])

    def test_rejects_missing_invalid_or_reordered_runs(self):
        for field, value in (
            ("index", 6),
            ("threads", 3),
            ("protocol_sha256", "bad"),
            ("compute_type", "float32"),
        ):
            changed = deepcopy(self.packets)
            changed[0][field] = value
            with self.assertRaises(ValueError):
                organize(self.spec, changed)
        with self.assertRaises(ValueError):
            organize(self.spec, self.packets[:-1])
        self.packets[0]["rows"][0]["lateness_us"] = []
        with self.assertRaisesRegex(ValueError, "timer"):
            organize(self.spec, self.packets)


if __name__ == "__main__":
    unittest.main()
