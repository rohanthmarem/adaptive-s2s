from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import decode_word_note_scores as score
import decode_word_note_stats as stats
from decode_word_note_panel import ARMS
from test_decode_word_note_scores import labels, packet

from adaptive_s2s.types import Transcript, Word


class Inference(unittest.TestCase):
    def test_sign_flip_counts_teams_not_words_or_clips(self):
        groups = [f"t{k}" for k in range(5) for _ in range(10)]
        result = stats.contrast(groups, [1] * 50, [5] * 50)
        self.assertEqual(result["p_two_sided"], 2 / 32)
        self.assertEqual(result["clusters"], 5)
        self.assertEqual(result["ci95"], [0.2, 0.2])
        self.assertEqual(result["delta"], 0.2)

    def test_small_and_empty_support(self):
        self.assertIsNone(stats.contrast(["a", "b"], [0, 0], [0, 0]))
        x = stats.contrast(["a", "b", "c"], [1, 0, 0], [2, 0, 0])
        self.assertIsNone(x["ci95"])
        self.assertEqual(x["p_two_sided"], 1.0)
        self.assertTrue(0 < x["valid_draws"] < 10000)
        with self.assertRaises(ValueError):
            stats.contrast(["a"], [1], [0])

    def test_holm_controls_three_joint_questions(self):
        results = {n: {"p_two_sided": p} for n, p in enumerate([0.2, 0.03, 0.04])}
        stats.adjust_holm(results)
        self.assertEqual([row["p_holm"] for row in results.values()], [0.2, 0.09, 0.09])


class Placement(unittest.TestCase):
    def test_deletion_and_repetition_stay_in_reference_denominator(self):
        ref = [("a", 0.0, 0.1), ("b", 0.1, 0.2), ("b", 0.2, 0.3), ("c", 0.3, 0.4), ("end", 0.5, 0.6)]
        text = Transcript("a b c", [Word("a", 0.0, 0.1), Word("b", 0.1, 0.2), Word("c", 0.3, 0.4)])
        data = score.boundary_errors(ref, dict.fromkeys(ARMS, text), 1.0)
        row = stats.placement([data])
        self.assertEqual(row["reference"], 5)
        self.assertEqual(row["pairs"]["reference"], {"matched": 2, "ambiguous": 2, "unmatched": 1})
        self.assertEqual(row["arms"]["whisper"]["both_within"], 2 / 5)
        self.assertEqual(row["arms"]["whisper"]["all_penalized_mae_ms"], 600.0)

    def test_both_edges_required_and_zero_length_is_missed(self):
        ref = [("a", 0.0, 0.08), ("b", 0.2, 0.4)]
        raw = Transcript("a b", [Word("a", 0.0, 0.0), Word("b", 0.16, 0.5)])
        better = Transcript("a b", [Word("a", 0.01, 0.07), Word("b", 0.2, 0.4)])
        data = score.boundary_errors(ref, {"whisper": raw, "gamma20": better, "wav2vec2": raw}, 0.5)
        result = stats.ami([data | {"team": "dev"}])
        self.assertEqual(result["pooled"]["arms"]["whisper"]["invalid_matched"], 1)
        self.assertEqual(result["paired_vs_whisper"]["gamma20"]["delta"], 1.0)

    def test_missing_whisper_transcription_retained(self):
        data = score.boundary_errors([("miss", 0.1, 0.2)], dict.fromkeys(ARMS, Transcript("", [])), 1.5)
        row = stats.placement([data])["arms"]["whisper"]
        self.assertEqual(row["both_within"], 0.0)
        self.assertEqual(row["all_penalized_mae_ms"], 1500.0)
        self.assertIsNone(row["matched_mae_ms"])


class Reporting(unittest.TestCase):
    def record(self, key):
        official = labels()
        raw = packet([200, 10, 12])
        moved = packet([10, 201, 4])
        timing = packet([112, 111, 56])
        return {
            "id": key,
            "ledger": official.ledger,
            "annotated_s": 0.6,
            "arms": {k: score.evaluate(raw if k == "whisper" else moved, timing, official) for k in ARMS},
        }

    def test_paired_ap_and_fixed_mark_recall(self):
        records = [self.record(k) for k in "bcj"]
        result = stats.ivie(records)
        self.assertEqual(result["totals"]["marks"], 6)
        self.assertEqual(result["totals"]["scored"], 9)
        candidate = result["ap"]["center"]["models"]["gamma20"]
        self.assertEqual(candidate["macro"]["acoustic"], 1.0)
        self.assertEqual(candidate["vs_whisper"]["timing"]["delta"], 0.0)
        self.assertEqual(candidate["vs_whisper"]["acoustic"]["p_holm"], 0.75)
        self.assertEqual(result["equal_duration"]["center"]["gamma20"]["pairs"], 6)
        profile = result["delivery"]["expanded"]["gamma20"]
        self.assertEqual(profile["calls"]["acoustic"]["fixed_mark_recall"], 1.0)
        self.assertEqual(profile["calls"]["timing_same_phrase"]["fixed_mark_recall"], 0.0)
        self.assertEqual(profile["calls"]["timing_own_uncalibrated_gate"]["calls"], 0)
        self.assertEqual(profile["recall_vs_whisper"]["center_marks"]["delta"], 1.0)

    def test_only_all_constant_recordings_can_drop(self):
        record = self.record("b")
        record["arms"]["whisper"]["ranking"]["center"]["ap"]["acoustic"] = None
        with self.assertRaises(ValueError):
            stats.ivie([record])

    def test_guard_missing_counts(self):
        record = self.record("b")
        record["ledger"]["marks"] += 1
        with self.assertRaises(ValueError):
            stats.ivie([record])


if __name__ == "__main__":
    unittest.main()
