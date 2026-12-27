import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from reasoning_note_labels import Evidence
from reasoning_note_meter import measure
from reasoning_note_metrics import (
    Table,
    contrast,
    gate_curve,
    groups_ci,
    hard_pairs,
    metrics,
    winners,
)
from reasoning_note_replay import VIEWS, evaluate, methods
from reasoning_note_retrieve import Utterance
from reasoning_note_score import merge_meeting


def ref(ids, peripheral=()):
    return Evidence(
        "specific",
        frozenset(ids),
        frozenset(peripheral),
        tuple(frozenset([v]) for v in ids),
        min(ids),
        0,
    )


class Metrics(unittest.TestCase):
    def test_weighting_and_ceiling(self):
        costs = {
            "text": [1, 3, 4],
            "attributed": [7, 9, 10],
            "query": [2],
            "header": [10],
        }
        record = metrics(ref([0, 1], [2]), [0, 2], costs, 0, 27, "attributed", 3)
        self.assertEqual(
            (record["recall"], record["precision"], record["f1"]), (0.5, 0.5, 0.5)
        )
        self.assertEqual(record["inclusive_precision"], 1)
        self.assertEqual(record["token_recall"], 0.25)
        self.assertEqual(record["token_precision"], 0.2)
        self.assertEqual(record["facet"], 0.5)
        self.assertEqual(
            record["total_tokens"],
            record["line_overhead"]
            + record["quoted_tokens"]
            + record["query_tokens"]
            + record["instructions"],
        )
        limited = metrics(ref([0, 1], [2]), [0], costs, 0, 25, "attributed", 3)
        self.assertFalse(limited["feasible"])
        self.assertEqual(limited["recall_ceiling"], 0.5)
        for invalid in ([0, 0], [3], [2, 1], [0, 1, 2]):
            with self.assertRaises(ValueError):
                metrics(ref([0, 1]), invalid, costs, 0, 27, "attributed", 3)

    def test_groups_not_queries(self):
        first = Table()
        second = Table()
        first.add("case", {"hit": 1})
        for _ in range(19):
            second.add("case", {"hit": 0})
        result = Table()
        for group in (first, second):
            result.add("case", group.summary()["case"])
        self.assertEqual(result.summary()["case"]["hit"], 0.5)

    def test_frozen_risk_grid_and_selection_ties(self):
        grid = [[(0.6, 0.4), (0.7, 0.5)], [(0.6, 0.4), (0.6, 0.3)]]
        self.assertEqual(gate_curve(grid)[0], 0.6)
        self.assertEqual(
            winners(
                {"b": {"f1": 0.4, "recall": 0.1}, "a": {"f1": 0.4, "recall": 0.1}},
                ["b", "a"],
            ),
            "b",
        )

    def test_pair_logic(self):
        labels = [ref([1]), ref([3]), ref([1, 3])]
        pairs = hard_pairs(
            ["What was paid?", "Who was paid?", "How much was it?"], labels
        )
        self.assertEqual(pairs, [(0, 1)])
        self.assertEqual(contrast(*labels[:2], [1], [3])["both_prefer_own"], 1)
        self.assertEqual(contrast(*labels[:2], [1, 3], [1, 3])["both_prefer_own"], 0)

    def test_uncertainty_preserves_connected_blocks(self):
        groups = {"a": 0, "b": 0, "c": 1}
        stats = groups_ci({"a": 1, "b": 1, "c": -1}, groups)
        self.assertAlmostEqual(stats["delta"], 1 / 3)
        self.assertEqual(stats["clusters"], 2)
        self.assertEqual(stats["paired95"], [-1.0, 1.0])
        self.assertEqual(stats["leave_group_out"], [-1.0, 1.0])
        self.assertEqual(stats["two_sided_sign_flip"], 1.0)

    def test_aggregation_with_visible_and_hidden_targets(self):
        units = [
            Utterance(value)
            for value in (
                "Not soda.",
                "Tea only.",
                "They support fees.",
                "Neither is final.",
            )
        ]
        q = ("Are fees final?", "Do they want soda?")
        costs = measure(str.encode, units, q)
        views = {view: evaluate(units, q, costs, view, methods())[0] for view in VIEWS}
        summary, calibration, n, pairs = merge_meeting(
            q,
            [ref([3]), ref([0])],
            range(4),
            units,
            costs,
            {"views": views},
            {"joint"},
            0.7,
            "ami",
        )
        self.assertEqual((n, pairs), (2, 1))
        self.assertEqual(len(calibration["joint"]), 2)
        self.assertEqual(summary.counts["half/absent/512/joint"], 1)
        self.assertEqual(summary.counts["half/present/512/joint"], 1)
        self.assertEqual(summary.counts["cuts/negated_core/512/joint"], 1)
        self.assertTrue(
            all(
                0 <= row["f1"] <= 1 for row in summary.summary().values() if "f1" in row
            )
        )
