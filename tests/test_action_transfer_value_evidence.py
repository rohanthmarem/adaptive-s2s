import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/reasoning/action_transfer_value.json"
RESULT = PLAN.with_name("action_transfer_value_dev.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ValueEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.study = json.loads(RESULT.read_text())
        self.dev = self.study["development"]
        self.train = self.study["training"]

    def test_training_and_clock_provenance(self):
        self.assertEqual(self.train["code"], self.dev["code"])
        self.assertEqual(self.train["code"][PLAN.name], sha(PLAN))
        self.assertEqual(self.train["service"], self.dev["service"])
        for name in ("", "_model", "_study"):
            path = ROOT / f"scripts/action_transfer_value{name}.py"
            self.assertEqual(self.dev["code"][path.name], sha(path))
        self.assertEqual(self.dev["lock_sha256"], self.study["training_sha256"])
        self.assertEqual(self.study["stream"]["development_sha256"], self.study["development_sha256"])
        self.assertEqual(self.study["stream"]["changed_decisions"], 0)
        self.assertFalse(self.study["stream"]["authority_granted"])
        self.assertIsNone(self.dev["verified_prompt_matches"])
        self.assertEqual(self.dev["held_files_opened"], 0)
        self.assertEqual(self.dev["new_model_decodes"], 0)
        self.assertLess(self.train["ended_utc"], self.dev["ended_utc"])

    def test_dispositions_and_worker_charge(self):
        data = self.dev["inputs"]["data"]
        self.assertEqual(self.dev["inputs"]["annotations"]["complete"], data["human_complete"])
        self.assertEqual(data["gates"], sum(data["outcomes"]))
        self.assertEqual(self.dev["frozen"]["always"]["launched"], data["gates"])
        self.assertEqual(self.dev["frozen"]["off"]["saved_ms"], 0)
        for name, row in self.dev["frozen"].items():
            self.assertEqual(row["launched"], row["canceled"] + row["potential"] + row["unknown"])
            self.assertEqual(row["launched"], sum(row["launch_by_delay"]))
            self.assertLessEqual(row["false"], row["canceled"])
            self.assertAlmostEqual(row["saved_ms"] / data["human_complete"], row["ms_per_complete"])
            self.assertAlmostEqual(
                row["saved_ms"] + row["spent_on_forced_cancels_ms"] + row["spent_on_unassessed_ms"],
                row["worker_ms"],
            )
            if name in self.dev["readiness"]:
                scenarios = self.dev["readiness"][name]
                self.assertEqual(scenarios[-1]["expected_worker_ms"], 0)
                self.assertAlmostEqual(
                    scenarios[0]["retention"][-1]["conditional_credit_ms_per_complete"],
                    row["ms_per_complete"],
                )
                self.assertEqual(row["shorter_quiet_ms_per_complete_same_eligibility"]["224"], 0)
                self.assertAlmostEqual(
                    row["shorter_quiet_ms_per_complete_same_eligibility"]["640"], row["ms_per_complete"]
                )

    def test_equal_resource_contrasts(self):
        for key, row in self.dev["matched"].items():
            if not row["arms"]:
                self.assertFalse(row["possible"])
                continue
            for field in row.get(
                "matched",
                {"canceled": ["canceled"], "worker": ["worker_ms"], "false": ["false"]}.get(key, []),
            ):
                costs = [result[field] for result in row["arms"].values()]
                self.assertAlmostEqual(min(costs), max(costs))
            for name, diff in row["unit_minus"].items():
                self.assertAlmostEqual(
                    diff["ms_per_complete"],
                    row["arms"]["unit"]["ms_per_complete"] - row["arms"][name]["ms_per_complete"],
                )
            if key == "joint":
                for action in row["arms"].values():
                    for field, limit in zip(
                        ["worker_ms", "canceled", "false"], self.dev["limits"], strict=True
                    ):
                        self.assertLessEqual(action[field], limit + 1e-5)

    def test_posthoc_resource_matching_preserves_constraints(self):
        self.assertEqual(
            self.study["balance_source_sha256"], sha(ROOT / "scripts/action_transfer_value_balance.py")
        )
        self.assertEqual(self.study["balance"]["source_sha256"], self.study["development_sha256"])
        report = self.study["balance"]["with_uninformed"]
        self.assertTrue(report["feasible"])
        for key, limit in zip(("worker_ms", "canceled", "false"), self.dev["limits"], strict=True):
            self.assertLessEqual(report[key], limit + 1e-6)
        for pair in report["ranges"].values():
            self.assertLessEqual(pair["lower"]["ms_per_complete"], pair["upper"]["ms_per_complete"])
            for row in pair.values():
                draw = row["draw_probabilities"]
                self.assertAlmostEqual(sum(draw.values()), 1)
                self.assertGreaterEqual(min(draw.values()), 0)
                for key in ("worker_ms", "canceled", "false"):
                    self.assertAlmostEqual(row[key], report[key], places=4)
                for field in (
                    "worker_ms",
                    "canceled",
                    "false",
                    "ms_per_complete",
                    "launched",
                    "unknown",
                    "potential",
                ):
                    total = 0
                    for label, weight in draw.items():
                        if "/" in label:
                            mode, arm = label.split("/")
                            source = self.dev["matched"][mode]["arms"][arm]
                        else:
                            source = self.dev["frozen"][label]
                        total += weight * source[field]
                    self.assertAlmostEqual(total, row[field], places=6)

    def test_guarded_training_locked_a_real_grid_entry(self):
        for arm, rule in self.train["selection"].items():
            choices = self.train["grid"][arm]
            self.assertEqual(len(choices), 18)

            def key(row):
                return (row["oof"]["saved_ms"], -row["oof"]["worker_ms"], -row["oof"]["canceled"])

            selected = max(choices, key=key)
            self.assertEqual(selected, {k: rule[k] for k in selected})
        by_name = {row["args"][0]: row for row in self.study["guarded_runs"]}
        for name in ("train_data", "fit", "dev_data", "evaluate", "verify"):
            row = by_name[name]
            self.assertEqual(row["status"], 0)
            self.assertIsNone(row["stop"])
            self.assertLessEqual(row["peak_mib"], 176)
            self.assertLess(row["growth_mib"], 16)
            self.assertGreaterEqual(row["free_mib"], 900)
            self.assertLessEqual(row["pressure"], 2)
            self.assertEqual(row["preflight"]["swapouts"], 0)
            self.assertGreaterEqual(row["preflight"]["seconds"], 5)
        self.assertLess(by_name["fit"]["ended_utc"], by_name["dev_data"]["ended_utc"])
