from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from decode_whisper_confirm import LOCK
from decode_whisper_report import (
    OUTPUT,
    batch_hash,
    describe,
    percentile,
    read,
    validate,
)


class TestConfirmation(unittest.TestCase):
    def setUp(self):
        self.batch = read(OUTPUT)["batches"][0]
        self.cases = read(LOCK)["batches"][0][1:]
        self.row = self.batch["rows"][0]

    def check(self):
        validate(self.batch, self.cases, batch_hash(0), [1000.0])

    def test_first_batch_requires_all_four_slots_in_fixed_order(self):
        self.check()
        self.batch["rows"].reverse()
        with self.assertRaisesRegex(ValueError, "order"):
            self.check()
        self.batch["rows"].pop()
        with self.assertRaisesRegex(ValueError, "batch"):
            self.check()

    def test_no_gain_for_redecode_or_silence(self):
        row = next(r for r in self.batch["rows"] if not r["offered"])
        row["lead_ms"] = row["alignment_ms"]
        with self.assertRaisesRegex(ValueError, "Miss credited"):
            self.check()

    def test_proposal_time_not_entire_recognition(self):
        self.row["lead_ms"] = self.row["asr_ms"]
        with self.assertRaisesRegex(ValueError, "Bad lead"):
            self.check()

    def test_cannot_include_a_failed_guard(self):
        self.batch["resources"]["swap_growth_mib"] = 0.25
        with self.assertRaisesRegex(ValueError, "budget"):
            self.check()

    def test_alignment_is_nested(self):
        self.row["find_alignment_ms"] = self.row["alignment_ms"] + 5
        with self.assertRaisesRegex(ValueError, "Nested timing"):
            self.check()

    def test_nonnumerical_cost_stops_aggregation(self):
        self.row["search_ms"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Invalid timing"):
            self.check()

    def test_percentile_is_linear_and_uses_unpaired_tails_separately(self):
        self.assertEqual(percentile([0, 10], 0.95), 9.5)
        self.assertEqual(describe([0, 100, 200])["p50"], 100)


if __name__ == "__main__":
    unittest.main()
