import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import policy_sina_common as common
from scripts import policy_sina_evaluate as evaluate
from scripts import policy_sina_readout as reader


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name)
        self.rows = [
            {
                "uid": f"private_{i:02}_{j:02}", "speaker": str(i), "sentence": 3,
                "style": style, "csif": ("train", "validation", "test")[i], "sicv": 3 - i,
            }
            for i in range(3) for j, style in enumerate(("PS-S", "PS-F"))
        ]
        self.enterContext(patch.object(evaluate, "FIT_PATH", self.folder / "predictions"))
        self.enterContext(patch.object(common, "PUBLIC", self.folder / "public"))
        self.enterContext(patch.object(common, "committed", side_effect=common.digest))
        self.enterContext(patch.object(evaluate, "locked", return_value=("frozen", {}, self.rows)))
        self.training = self.enterContext(patch.object(evaluate.targets, "training", return_value=np.array([-1, 1] * 2)))
        self.evaluation = self.enterContext(patch.object(
            evaluate.targets, "evaluation", return_value=(np.array([-1.0, 1.0] * 3), 1, {}),
        ))
        scores = {arm: np.zeros(2) for arm in reader.ARMS}
        self.enterContext(patch.object(reader, "forecast", return_value=(
            scores, {name: array > 0 for name, array in scores.items()},
            {name: {"regression": 1.0, "classification": 0.1} for name in reader.METHODS},
        )))

    def test_only_outer_training_targets_passed_to_fit_then_common_score(self):
        for name in evaluate.report.SPLITS:
            evaluate.fit(name)
            seen = self.training.call_args.args[0]
            allowed = reader.split(self.rows, name).fit
            self.assertEqual(seen, [self.rows[i] for i in allowed])
            self.evaluation.assert_not_called()
            self.assertNotIn("private_", (common.PUBLIC / f"forecast_{name}.json").read_text())
        receipt = evaluate.score()
        self.evaluation.assert_called_once_with(self.rows)
        raw = common.checked(common.PUBLIC / "report.json", receipt)
        self.assertNotIn(b"private_", raw)
        report = json.loads(raw)["results"]["SICV"]
        self.assertEqual(report["pairs"]["records"], 6)
        self.assertEqual(report["strict_pairs"]["records"], 5)
        self.assertEqual(report["omitted_matched_pairs"]["directional"], 1)

    def test_missing_stale_or_changed_prediction_seals_do_not_open_held_targets(self):
        for name in evaluate.report.SPLITS[:-1]:
            evaluate.fit(name)
        with self.assertRaises(FileNotFoundError):
            evaluate.score()
        self.evaluation.assert_not_called()
        evaluate.fit("sicv3")
        with self.assertRaisesRegex(ValueError, "seal"):
            evaluate.sealed(self.rows, "wrong")
        path = evaluate.FIT_PATH / "sicv3.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "digest"):
            evaluate.score()
        self.evaluation.assert_not_called()

    def test_registration_requires_the_exact_terminal_receipt_on_the_same_input(self):
        path = common.PUBLIC / "capture.json"
        fields = {"study": "P75B", "stage": "terminal_views", "input_sha256": "start"}
        stamp = common.publish(path.name, fields)
        self.assertEqual(evaluate.capture_stamp(path, "start"), (path, stamp))
        with self.assertRaises(ValueError):
            evaluate.capture_stamp(path, "different")
        with self.assertRaises(ValueError):
            evaluate.capture_stamp(path.with_name("census_b.json"), "start")
        for field in ("study", "stage", "protocol_sha256"):
            path.write_bytes(common.encoded({"protocol_sha256": common.PLAN_SHA, **fields, field: "changed"}))
            with self.assertRaises(ValueError):
                evaluate.capture_stamp(path, "start")
        self.training.assert_not_called()
        self.evaluation.assert_not_called()

    def test_feature_lock_changes_block_all_target_reads(self):
        prior = {"capture": "experiments/unused.json", "protocol_sha256": common.PLAN_SHA}
        with (
            patch.object(common, "receipt", return_value=(prior, "receipt")),
            patch.object(evaluate, "register_data", return_value=({"different": True}, {}, self.rows)),
            patch.object(evaluate, "locked", new=self.real_lock),
        ):
            with self.assertRaisesRegex(ValueError, "registered source"):
                evaluate.fit("csif")
        self.training.assert_not_called()
        self.evaluation.assert_not_called()

    real_lock = staticmethod(evaluate.locked)
