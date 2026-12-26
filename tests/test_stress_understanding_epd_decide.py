import unittest

from scripts.stress_understanding_epd_decide import ARMS, decide, strict_difference


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.good = {"ci95": [0.1, 0.3]}
        self.bad = {"ci95": [-0.1, 0.2]}
        self.report = {
            k: {
                "advantages": dict.fromkeys(("neutral", "randomized", "other", "position"), self.good),
                "actors": {s: {"accuracy": 0.64} for s in range(6)},
                "same_input_advantage": self.good,
            }
            for k in ARMS
        }
        self.report["incremental_minus_raw"] = self.bad
        self.strict = dict.fromkeys(ARMS, self.good)
        self.negative = {
            "fact_intervention": {"wrong": 0, "conflicting": 0},
            "stress_asr": {"gain": self.good},
        }

    def verdict(self, same=True):
        return decide(self.report, self.strict, same, self.negative)

    def test_reply_experiment_does_not_license_deployment_or_timing_claim(self):
        result = self.verdict()
        self.assertEqual(result["independent_reply_trial"], "GO")
        self.assertFalse(result["incremental_timing_improvement"])
        self.assertEqual(result["use_for_live_replies"], "STOP")
        self.assertIn("no_listener_reply_labels", result["live_blockers"])

    def test_no_selection_of_best_arm(self):
        self.report["raw"]["advantages"]["other"] = self.bad
        result = self.verdict()
        self.assertTrue(result["reference_primary"])
        self.assertEqual(result["independent_reply_trial"], "STOP")
        self.report["incremental_minus_raw"] = self.good
        self.assertTrue(self.verdict()["incremental_timing_improvement"])
        self.assertFalse(self.verdict(False)["incremental_timing_improvement"])

    def test_cannot_count_ties_as_strict_pair_wins(self):
        scores = {"a": 1, "b": 0.5, "c": 1, "d": 1, "e": 0, "f": 0}
        other = {"a": "b", "b": "a", "c": "d", "d": "c", "e": "f", "f": "e"}
        paired = strict_difference(scores, other, {k: k for k in scores})
        self.assertEqual(paired["delta"], 0)
        self.assertEqual(paired["clusters"], 3)
        self.strict["incremental"] = paired
        self.assertEqual(self.verdict()["independent_reply_trial"], "STOP")

    def test_actor_and_text_only_failure_do_not_pass(self):
        self.report["raw"]["actors"][1]["accuracy"] = 0.5
        self.assertFalse(self.verdict()["arm_evidence"]["raw"]["go"])
        self.report["reference"]["same_input_advantage"] = None
        self.assertFalse(self.verdict()["arm_evidence"]["reference"]["go"])
        self.negative["fact_intervention"]["conflicting"] = 2
        self.assertIn("factual_control_violations", self.verdict()["live_blockers"])
