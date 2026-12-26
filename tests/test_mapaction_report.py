import unittest
from copy import deepcopy

from scripts.mapaction_audit import check_counts
from scripts.mapaction_data import ACTS
from scripts.mapaction_report import finite, heads, indexed, measure


class PublishedMetrics(unittest.TestCase):
    def setUp(self):
        self.items = [
            {
                "id": str(i),
                "act": act,
                "group": i % 2,
                "speaker": "p",
                "dialogue": "d",
                "frames": 2000,
                "text": "example",
                "target": 0 if i == 0 else 1 if i < 3 else None,
                "next_reply": i % 2,
            }
            for i, act in enumerate(ACTS)
        ]
        self.by_id = {r["id"]: r for r in self.items}
        self.actions = [0, 1, -1, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1]
        rank = {s: float(i) for i, s in enumerate(self.by_id)}
        self.metrics = measure(
            self.items,
            self.by_id,
            {"target": {"primary": [("1", "0")]}, "next_reply": {"primary": [("1", "0")]}},
            (rank, indexed(self.by_id, self.actions), rank),
            None,
        )

    def test_only_explicit_decisions_get_credit(self):
        confirmed = check_counts(self.metrics, self.actions)
        self.assertEqual(sum(confirmed.values()), 1)
        self.assertEqual(self.metrics["matched"]["primary"]["both_right"], 1)
        self.assertEqual(self.metrics["all"]["request_recall"], 0.5)
        self.assertEqual(self.metrics["all"]["request_precision"], 0.5)

    def test_incompatible_published_counts_are_rejected(self):
        for field in ("request_precision", "request_recall", "other_to_request", "request_calls"):
            bad = deepcopy(self.metrics)
            bad["all"][field] += 1
            with self.assertRaises(ValueError):
                check_counts(bad, self.actions)
        bad = deepcopy(self.metrics)
        bad["matched"]["primary"]["either_abstained"] = 1
        with self.assertRaises(ValueError):
            check_counts(bad, self.actions)
        with self.assertRaises(ValueError):
            check_counts(self.metrics, [3, *self.actions[1:]])

    def test_no_auxiliary_score_for_the_direct_head(self):
        result = heads(self.items, {"auxiliary": [-1] * len(ACTS), "coarse": [0, 1, 1] + [2] * 10})
        self.assertEqual(result, {"coarse_accuracy": 1, "auxiliary_accuracy": None})
        for invalid in ([1], [1, float("nan")], [1, 2]):
            with self.assertRaises(ValueError):
                finite(invalid, 2, -1, 1)
