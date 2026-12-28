import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_v6_assignment as runner
from scripts import v6_prosem as ps


class AssignmentJobs(unittest.TestCase):
    def test_frozen_receipts_names_and_identifiers(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ps, "RESULTS", Path(tmp)):
            for stage in runner.PLAN["locks"]:
                self.assertEqual(runner.receipt(stage), Path(tmp) / f"assignment_{stage}.json")
            for bad in ("first", "test2", "../inputs", "not_a_key", ""):
                with self.assertRaises(ValueError):
                    runner.receipt(bad)
            invalid = ["0" * 31, "../" + "1" * 32, "aA" * 16, "a-b", "A" * 32]
            for job in invalid:
                with self.assertRaises(ValueError):
                    runner.result("first", job)
            with self.assertRaises(ValueError):
                runner.result("objective", "a" * 32)
            self.assertEqual(
                runner.result("third", "1" * 32), runner.ROOT / "runs" / "third" / ("1" * 32)
            )

    def test_inputs_must_match_entire_parent_and_training_plan(self):
        parent = {"language": {"a": {"train": "hello"}}, "speakers": ["a", "b"], "plan": "old"}
        with (
            patch.object(runner.prior.cut, "inputs", return_value=parent),
            patch.object(runner, "basis", return_value="new"),
        ):
            original = copy.deepcopy(parent)
            record = runner.manifest()
            self.assertEqual(parent, original)
            self.assertEqual(record["plan"], "new")
            self.assertEqual(record["parent"], "old")
            with (
                patch.object(ps, "committed", return_value="123"),
                patch.object(ps, "checked", return_value=record),
            ):
                self.assertEqual(runner.inputs(), record)
            altered = copy.deepcopy(record)
            altered["language"]["a"]["train"] = "different"
            with (
                patch.object(ps, "committed", return_value="123"),
                patch.object(ps, "checked", return_value=altered),
                self.assertRaises(ValueError),
            ):
                runner.inputs()

    def test_study_only_changes_seed_and_keeps_shared_features(self):
        self.assertEqual(
            runner.PLAN["study_seeds"], {"first": 8441, "second": 9029, "third": 11213}
        )
        for study, arms in runner.PLAN["studies"].items():
            self.assertEqual(arms, list(runner.PLAN["arms"]))
            with (
                patch.object(runner, "inputs", return_value={"input": "locked"}),
                patch.object(runner.prior.cut, "inputs", return_value={}),
                patch.object(
                    runner.prior, "files", return_value={"asset": Path("asset")}
                ) as staged,
            ):
                with self.assertRaises(ValueError):
                    runner.files({}, study)
                files = runner.files({"input": "locked"}, study)
                staged.assert_called_once_with({}, "objective")
                self.assertEqual(files["asset"], Path("asset"))
                self.assertEqual(files["plan.json"], runner.DESIGN)
                self.assertEqual(files["inputs.json"], runner.receipt("inputs"))
                self.assertEqual(files["v6_assignment_gpu.py"], runner.TRAINER)
                self.assertEqual(
                    files["v6_assignment_loss.py"], Path("scripts/v6_assignment_loss.py")
                )

    def test_refuse_changed_aggregate(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(ps, "RESULTS", Path(tmp)),
            patch.object(runner, "basis", return_value="approved"),
            patch.object(ps, "committed", side_effect=ps.digest),
        ):
            runner.seal("first_predictions", {"summary": [12]})
            self.assertEqual(runner.sealed("first_predictions"), {"summary": [12]})
            with self.assertRaises((ValueError, FileExistsError)):
                runner.seal("first_predictions", {"summary": [11]})
            with (
                patch.object(runner, "basis", return_value="invalid"),
                self.assertRaises(ValueError),
            ):
                runner.sealed("first_predictions")
