from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import decode_word_note_scores as score
from decode_word_note_panel import independent


def packet(scores, intervals=None):
    times = intervals or [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6)]
    return {
        "audio_ms": 1000,
        "delay_ms": 0,
        "focus": {"available_ms": 1000},
        "words": [
            {"text": text, "start": a, "end": b, "focus_id": s, "prob": 0.9}
            for text, (a, b), s in zip(["a", "new", "day"], times, scores, strict=True)
        ],
    }


def labels():
    return score.assign(
        [("a", 0, 10), ("new", 10, 20), ("day", 20, 30)],
        {"P": [0.3, 0.31], "%": [0, 0.6]},
        ["A", "new", "day."],
    )


class Selection(unittest.TestCase):
    def test_no_padded_overlap_with_prior_or_selected(self):
        rows = [
            {"start": a, "stop": b, "id": i}
            for i, (a, b) in enumerate([(1, 5), (0, 3), (4, 7), (7, 11), (12, 30)])
        ]
        self.assertEqual([r["id"] for r in independent(rows, [(3, 4), (9, 12)])], [1, 2, 4])


class WordClock(unittest.TestCase):
    def test_fixed_centers_and_fixed_spans_disagree_on_long_words_and_ties(self):
        assigned = score.assign(
            [("a", 0, 10), ("b", 10, 20), ("long", 20, 60)],
            {"P": [0.1, 0.2, 0.41, 0.8, 1.1], "%": [0, 1.2]},
            ["a", "b", "long"],
        )
        self.assertEqual(assigned.center, ((0,), (), (3,)))
        self.assertEqual(assigned.span, ((0,), (1,), (2, 3, 4)))
        self.assertEqual(
            assigned.ledger["assignment"]["center"], {"matched": 2, "time_tie": 1, "unassigned": 2}
        )

    def test_unmatched_marks_not_reassigned_to_nearby_whisper_words(self):
        result = score.assign(
            [("a", 0, 10), ("z", 10, 12), ("b", 12, 18)], {"P": [0.23], "%": [0, 0.36]}, ["a", "b"]
        )
        self.assertEqual(result.ledger["assignment"]["center"], {"unmatched": 1})
        self.assertEqual(result.labels("center").sum(), 0)

    def test_ambiguous_lexical_match_counted_and_excluded_for_all_arms(self):
        result = score.assign(
            [("a", 0, 10), ("a", 10, 20), ("b", 20, 30)], {"P": [0.1, 0.3, 0.5], "%": [0, 0.6]}, ["a", "b"]
        )
        self.assertEqual(result.ledger["assignment"]["center"], {"ambiguous": 2, "matched": 1})
        self.assertEqual(result.indices.tolist(), [1])
        self.assertEqual(result.labels("center").tolist(), [1])

    def test_mask_and_labels_do_not_move_with_emitted_intervals(self):
        reference = labels()
        data = packet([5, 201, 8])
        moved = packet([5, 201, 8], [(0.0, 0.05), (0.05, 0.08), (0.08, 0.1)])
        a, b = (score.evaluate(p, p, reference) for p in (data, moved))
        self.assertEqual(a["ranking"]["center"]["ap"]["acoustic"], b["ranking"]["center"]["ap"]["acoustic"])
        ca, cb = [x["profiles"]["expanded"]["acoustic"] for x in (a, b)]
        self.assertEqual((ca["marks"], cb["marks"]), (2, 0))
        self.assertEqual(ca["center_marks"], cb["center_marks"])
        self.assertEqual(cb["center_marks"], 2)

    def test_interval_overlap_rejected(self):
        with self.assertRaises(ValueError):
            score.assign([("a", 0, 10), ("b", 9, 11)], {"P": [0.1], "%": [0, 0.2]}, ["a", "b"])


class Controls(unittest.TestCase):
    def test_average_precision_groups_ties(self):
        y = [1, 0, 1, 0]
        self.assertAlmostEqual(score.average_precision(y, [10, 10, 9, 8]), 0.5 * (0.5 + 2 / 3))
        self.assertEqual(score.average_precision(y, [0, 0, 0, 0]), 0.5)
        self.assertIsNone(score.average_precision([1, 1], [1, 2]))
        with self.assertRaises(ValueError):
            score.average_precision(y, [1, 2, 3, np.nan])

    def test_concordance_requires_identical_fixed_width(self):
        counts = score.concordance([1, 0, 0, 1], [8, 3, 8, 3], [1, 1, 1, 4])
        self.assertEqual(counts, {"pairs": 2, "wins": 1, "ties": 1})

    def test_timing_only_call_count_not_silently_yoked_to_acoustic(self):
        result = score.postpack(packet([4, 230, 4]), packet([8, 8, 7]), labels(), 51)
        self.assertEqual(result["acoustic"]["calls"], 1)
        self.assertEqual(result["acoustic"]["center_hits"], 1)
        self.assertEqual(result["timing_same_phrase"]["calls"], 1)
        self.assertEqual(result["timing_own_uncalibrated_gate"]["calls"], 0)
        self.assertEqual(result["rotated_same_phrase"]["center_hits"], 0)

    def test_timing_packet_must_keep_original_word_times(self):
        with self.assertRaises(ValueError):
            score.postpack(
                packet([4, 230, 4]), packet([4, 230, 4], [(0, 0.12), (0.2, 0.4), (0.4, 0.6)]), labels(), 51
            )

    def test_selected_duration_is_clipped_union(self):
        self.assertAlmostEqual(
            score.occupied([(0, 0.25), (0.2, 0.5), (0.4, 0.48), (0.55, 0.8)], 0.1, 0.7), 0.55
        )


if __name__ == "__main__":
    unittest.main()
