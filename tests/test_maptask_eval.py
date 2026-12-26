import itertools
import math
import unittest
from random import Random

from scripts.maptask_eval import (
    auc,
    clustered,
    evaluate,
    load_records,
    match,
    optimal_pairs,
    sign_probability,
)


def row(key, label, duration, person="A", role="g", dialogue="C"):
    return {
        "id": key,
        "text": "right",
        "target": label,
        "act": "align" if label == 1 else "acknowledge",
        "speaker": person,
        "group": "q1e" if person == "A" else "q2n",
        "dialogue": dialogue,
        "role": role,
        "overlap_frames": 0,
        "frames": duration,
        "next_reply": int(label == 0),
    }


class PairSelection(unittest.TestCase):
    def test_minimum_log_difference_with_caliper_against_all_assignments(self):
        rng = Random(1389)
        for ratio in (None, 1.25):
            for _ in range(80):
                pos = [row("a" + str(i), 1, rng.randrange(110, 240)) for i in range(rng.randrange(1, 5))]
                neg = [row("b" + str(i), 0, rng.randrange(100, 220)) for i in range(rng.randrange(1, 5))]
                by_id = {r["id"]: r["frames"] for r in pos + neg}
                got = optimal_pairs(pos, neg, ratio)

                def best_pairs(pos=pos, neg=neg, ratio=ratio):
                    for count in range(min(len(pos), len(neg)), -1, -1):
                        candidates = []
                        for left in itertools.combinations(pos, count):
                            for right in itertools.permutations(neg, count):
                                pairs = [(a["frames"], b["frames"]) for a, b in zip(left, right, strict=True)]
                                if ratio is None or all(max(a, b) <= ratio * min(a, b) for a, b in pairs):
                                    candidates.append(sum(abs(math.log(a / b)) for a, b in pairs))
                        if candidates:
                            return count, min(candidates)

                expected, loss = best_pairs()
                self.assertEqual(len(got), expected)
                cost = sum(abs(math.log(by_id[a] / by_id[b])) for a, b in got)
                self.assertAlmostEqual(cost, loss)
                self.assertEqual(len({k for item in got for k in item}), 2 * len(got))

    def test_cardinality_and_duration_are_deterministic(self):
        records = [row("x", 1, 400), row("a", 0, 500), row("b", 0, 450), row("c", 1, 500, person="Z")]
        self.assertEqual(match(records), [("x", "b")])
        self.assertEqual(match(records[::-1]), [("x", "b")])
        self.assertEqual(match(records, ratio=1.1), [])
        records[2]["role"] = "f"
        self.assertEqual(match(records, ratio=1.25), [("x", "a")])
        records[1]["text"] = "okay"
        self.assertEqual(match(records), [])

    def test_blind_loader_cannot_read_test_answers(self):
        with self.assertRaises(ValueError):
            load_records("test", labels=True)


class Evaluation(unittest.TestCase):
    def setUp(self):
        self.data = [
            row("a", 1, 100),
            row("b", 0, 110),
            row("c", 1, 120, person="B"),
            row("d", 0, 145, person="B"),
        ]
        self.flat = {r["id"]: 0 for r in self.data}
        self.scores = {"a": 2, "b": -1, "c": 1, "d": 0}

    def test_text_only_ties_and_exact_paired_gain(self):
        result = evaluate(self.data, self.scores, baseline=self.flat)
        p = result["matched"]["primary"]
        self.assertEqual(p["both_right"], 2)
        self.assertEqual(p["baseline_rank"], 0.5)
        self.assertEqual(p["speaker_vs_baseline"]["delta"], 0.5)
        self.assertEqual(p["speaker_vs_baseline"]["two_sided_sign_p"], 0.5)
        self.assertEqual(result["matched"]["duration"]["pairs"], 2)
        self.assertEqual(result["balanced_accuracy"], 1)
        self.assertEqual(result["auc"], 1)

    def test_reply_only_and_overlapping_audio_subsets(self):
        self.data[0]["overlap_frames"] = 5
        self.data[1]["dialogue"] = "new"
        result = evaluate(self.data, self.scores, task="next_reply")
        self.assertEqual(result["matched"]["no_overlap"]["pairs"], 1)
        self.assertEqual(result["matched"]["dialogue"]["pairs"], 1)
        self.assertEqual(result["matched"]["primary"]["both_wrong"], 2)
        self.assertEqual(result["auc"], 0)

    def test_ineligible_scores_allowed_and_no_dropped_positive(self):
        self.data.append({**row("extra", None, 450), "act": "ready"})
        self.assertEqual(evaluate(self.data, self.scores)["n"], 4)
        result = evaluate(self.data, {**self.scores, "extra": 2})
        self.assertEqual(result["predicted_request"]["ready"]["rate"], 1)
        for values in ({"a": 1}, {**self.scores, "a": float("nan")}):
            with self.assertRaises(ValueError):
                evaluate(self.data, values)

    def test_auc_and_cluster_boundaries(self):
        self.assertEqual(auc(self.data, self.flat, "target"), 0.5)
        self.assertEqual(sign_probability([1, 0.5, -0.5]), 0.75)
        self.assertIsNone(clustered([1, 1], ["same", "same"])["ci95"])
        self.assertIsNone(clustered([], [])["delta"])
