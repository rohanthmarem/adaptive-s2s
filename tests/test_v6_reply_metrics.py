from unittest import TestCase

import numpy as np

from scripts import v6_reply_metrics as metrics
from scripts import v6_reply_report as report


def sample_panel():
    return {
        "clips": [
            {"speaker": "A", "script_id": "s", "target_reply": reply, "delivery": label}
            for label, reply in (
                ("neutral", "hello friend"),
                ("sad", "thinking of you"),
                ("angry", "let me solve it"),
            )
        ],
        "choices": {"s": ["thinking of you", "hello friend", "let me solve it"]},
        "pairs": [(0, 1), (0, 2)],
        "expressive_pairs": [(1, 2)],
    }


class PreferenceTest(TestCase):
    def test_direction_cancels_text_preferences_but_strict_requires_both(self):
        baseline = np.array([[-4.0, -1.0, -3.0]] * 3)
        scores = baseline + np.array([[0, 0.2, 0], [0.5, 0, -0.3], [0.4, -0.3, 0.6]])
        panel = sample_panel()
        texts = [r["target_reply"] for r in panel["clips"]]
        result = metrics.grade(panel, texts, scores, baseline, [5, 5, 8], [0.1, 0.3, 0.05])
        self.assertEqual(len(result["primary"]), 2)
        first, second = result["primary"]
        self.assertEqual(first["hits"], 1)
        self.assertFalse(first["both"])
        self.assertTrue(first["direction"])
        self.assertTrue(first["residual"])
        self.assertTrue(first["free"])
        self.assertTrue(first["equal_count"])
        self.assertFalse(second["within_one"])
        self.assertTrue(second["quieter"])
        self.assertTrue(result["expressive"][0]["free"])
        self.assertEqual(metrics.summary(result["primary"])["actors"], 1)
        self.assertEqual(metrics.summary(result["primary"])["hits"], 2)
        self.assertEqual(metrics.summary(result["primary"])["free"], 2)

    def test_equal_answers_and_ties_never_earn_credit(self):
        baseline = np.zeros((3, 3))
        text = metrics.grade(sample_panel(), ["Same"] * 3, baseline, baseline, [2] * 3, [0.2] * 3)
        for row in text["primary"] + text["expressive"]:
            for metric in (
                "hits",
                "both",
                "direction",
                "free",
                "free_direction",
                "residual",
                "opposite",
            ):
                self.assertFalse(row[metric])
            self.assertTrue(row["same"])
            self.assertTrue(row["tie"])

    def test_neutral_duplicate_stays_included_and_crossed_audio_counts_as_reversed(self):
        scores = np.array([[-0.1, -3, -0.2], [-3, -0.1, -0.2], [-0.2, -0.1, -4]])
        out = metrics.grade(
            sample_panel(),
            ["thinking of you", "hello friend", "hello friend"],
            scores,
            scores,
            [7, 8, 7],
            [0.2, 0.3, 0.4],
        )
        self.assertEqual(len(out["primary"]), 2)
        self.assertTrue(all(row["opposite"] for row in out["primary"]))
        self.assertFalse(out["primary"][0]["free"])
        self.assertTrue(out["primary"][0]["free_opposite"])

    def test_clustered_intervals_and_gate_use_subject_not_repeat_votes(self):
        panel = sample_panel()
        scores = np.array([[-1.0, 0.0, -1.0], [0.0, -1.0, -1.0], [-1.0, -1.0, 0.0]])
        rows = metrics.grade(
            panel, ["a", "b", "c"], scores, np.zeros_like(scores), [6] * 3, [0.2] * 3
        )["primary"]
        more = [row | {"actor": str(j)} for j in range(6) for row in rows]
        compare = metrics.compare(more, [row | {"both": False} for row in more], draws=127)
        self.assertEqual(compare["both"]["delta"], 1.0)
        self.assertEqual(compare["both"]["interval"], [1.0, 1.0])
        self.assertEqual(compare["both"]["p_actor_sign"], 0.03125)
        self.assertEqual(compare["both"]["wins"], 12)
        with self.assertRaises(ValueError):
            metrics.compare(more, more[::-1])

    def test_group_agreement_respects_number_of_slots(self):
        payload = {
            "generated": np.array([[4, 2, 0], [4, 5, 2]]),
            "lengths": np.array([2, 3]),
            "logp": np.array([[-1.0, -2.0], [-1.0, -2.0]]),
        }
        report.validate(payload, 2, 2, 0, [2], 3)
        with self.assertRaises(ValueError):
            report.validate(
                payload | {"generated": np.array([[4, 2, 0], [2, 5, 2]])}, 2, 2, 0, [2], 3
            )
        with self.assertRaises(ValueError):
            report.validate(payload | {"lengths": np.array([1, 3])}, 2, 2, 0, [2], 3)
        with self.assertRaises(ValueError):
            report.validate(payload | {"logp": np.ones((2, 2))}, 2, 2, 0, [2], 3)

    def test_recompute_pair_objective_separately(self):
        import math

        x = np.array([[-1.0, -1.0, -1.0, -1.0], [-1.0, -1.5, -2.0, -3.0]])
        loss = report.cost(x, 4, 0.25)
        self.assertAlmostEqual(loss[0], math.log(2) / 4 + 0.25)
        self.assertAlmostEqual(
            loss[1], (math.log1p(math.exp(-2)) + math.log1p(math.exp(-4))) / 8 + 0.375
        )
        with self.assertRaises(ValueError):
            report.cost(x[:, :3], 4, 0.25)

    def test_thresholds_require_both_intervals_and_no_hidden_script_loss(self):
        primary = {"both": {"interval": [0.001, 0.13], "delta": 0.07}}
        effects = {
            "paired_vs_" + arm: {"primary": primary}
            for arm in ("shuffled", "timing", "text", "init")
        }
        summaries = {
            "paired": {"script": {"s1": {"both": 2}, "s2": {"both": 4}}},
            "shuffled": {"script": {"s1": {"both": 2}, "s2": {"both": 1}}},
        }
        self.assertTrue(metrics.gate(effects, summaries)["passed"])
        summaries["paired"]["script"]["s1"]["both"] = 1
        self.assertFalse(metrics.gate(effects, summaries)["passed"])
        summaries["paired"]["script"]["s1"]["both"] = 3
        effects["paired_vs_timing"] = {"primary": {"both": {"interval": [0.0, 0.1], "delta": 0.06}}}
        self.assertFalse(metrics.gate(effects, summaries)["passed"])

    def test_the_two_sides_are_reported_even_when_only_the_neutral_answer_wins(self):
        zero = np.zeros((3, 3))
        scores = zero.copy()
        scores[:, 1] = 1
        output = metrics.grade(
            sample_panel(), ["hello friend"] * 3, scores, zero, [5] * 3, [0.2] * 3
        )
        block = metrics.aggregate(output)["primary"]
        self.assertEqual((block["first_hit"], block["second_hit"], block["both"]), (2, 0, 0))
        self.assertEqual((block["hits"], block["direction"], block["same"]), (2, 0, 2))

    def test_lock_checks_every_epoch_and_the_first_minimum(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        values = np.full((4, 120), -1, dtype=np.float32)
        values[0, ::2] = -2
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scores.npy"
            np.save(path, values, allow_pickle=False)
            config = {
                "training": [2.0] * 4,
                "validation": report.cost(values, 4, 0.25).tolist(),
                "epoch": 2,
                "parameters": 5,
                "swaps": [201] * 4,
                "replay_error": 0.004,
            }
            report.verify_fit(path, config, "shuffled")
            for changes in (
                {"epoch": 3},
                {"epoch": 1},
                {"swaps": [0] * 4},
                {"replay_error": 0.006},
                {"validation": [0.0] * 4},
            ):
                with self.assertRaises(ValueError):
                    report.verify_fit(path, config | changes, "shuffled")
            with self.assertRaises(ValueError):
                report.verify_fit(path, config, "paired")
