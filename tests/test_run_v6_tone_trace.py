import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_v6_tone_trace as trace


def example():
    values = {k: 0.0 for k in trace.NUMERIC}
    values |= {"argmax_changes": 0, "stop_flips": 0, "rows": 60}
    return {
        "overall": values,
        "at_stop": {"rows": 60},
        "late": {"rows": 0, "argmax_changes": 0},
        "by_position": {"0": {"rows": 60, "argmax_changes": 0}},
        "at_cap": 0,
        "empty": 60,
        "generated_tokens": 60,
        "queries": 12,
        "paths": 60,
        "incremental_forwards": 12,
        "reference_forwards": 12,
        "passed": True,
        "behavior_passed": True,
        "numeric_passed": True,
        "limits": dict(trace.LIMITS),
    }


class Tests(unittest.TestCase):
    def test_records_finite_counterevidence(self):
        report = example()
        trace.validate(report)
        report["overall"]["cross_regret"] = 1.0
        with self.assertRaises(ValueError):
            trace.validate(report)
        report["numeric_passed"] = report["passed"] = False
        trace.validate(report)

    def test_requires_stop_accounting(self):
        for key in (
            "at_cap",
            "queries",
            "paths",
            "empty",
            "generated_tokens",
            "incremental_forwards",
            "reference_forwards",
        ):
            report = example()
            report[key] = -1
            with self.assertRaises(ValueError):
                trace.validate(report)

    def test_preserves_early_changes(self):
        report = example()
        report["overall"]["argmax_changes"] = 1
        report["by_position"]["0"]["argmax_changes"] = 1
        with self.assertRaises(ValueError):
            trace.validate(report)
        report["behavior_passed"] = report["passed"] = False
        trace.validate(report)

    def test_no_nans_threshold_or_split_edits(self):
        for section, key, new in (
            ("overall", "logits_max_abs", float("nan")),
            ("limits", "cross_regret", 1.0),
            ("at_stop", "rows", 59),
        ):
            report = example()
            report[section][key] = new
            with self.assertRaises(ValueError):
                trace.validate(report)

    def test_annotates_parent_without_mutation(self):
        parent = {
            "study": "tone_rollout",
            "files": {"train_tone.npz": "sha", "v6_tone_rollout_gpu.py": "gpu"},
            "trainer": "gpu",
        }
        before = copy.deepcopy(parent)
        extra = {"v6_tone_stop_trace.py": "trace", trace.HERE.name: "launcher"}
        signature = trace.extend(parent, extra, "plan")
        self.assertEqual(before, parent)
        self.assertEqual(signature["files"], parent["files"] | extra)
        self.assertEqual(signature["trainer"], "launcher")
        self.assertEqual(signature["parent"], parent)
        self.assertEqual(signature["design"], "plan")
        for invalid in (
            {"dev_tone.npz": "sha"},
            {"train_tone.npz": "other"},
            {trace.HERE.name: "other"},
        ):
            with self.assertRaises(ValueError):
                trace.extend(parent, extra | invalid, "plan") if len(
                    invalid | extra
                ) > 2 else trace.extend(parent, invalid, "plan")

    def test_invalid_request(self):
        with tempfile.TemporaryDirectory() as root:
            for job in ("", "00", "../temp", "a" * 33):
                with self.assertRaises(ValueError):
                    trace.folder(job)
            with patch.object(trace, "WORK", Path(root)):
                self.assertEqual(trace.folder("a" * 32), Path(root) / ("a" * 32))

    def test_rejects_study_and_source_swaps(self):
        header = {
            "files": {"inputs.json": "a", "context.pt": "p"},
            "design": "plan",
            "hardware": {"device": "T4"},
        }
        record = {
            "job": "a" * 32,
            "study": "tone_stop_trace",
            "source": "mark",
            "plan": "plan",
            "hardware": header["hardware"],
            "device": "Tesla T4",
            "inputs": "a",
            "model_sha": trace.POPULATION["model_sha256"],
            "parameters": 752393024,
            "unchanged": True,
            "context_sha": trace.POPULATION["context_sha256"],
            "audit": example(),
            "outputs": {"trace.npz": "sha"},
            "peak_bytes": 1,
            "seconds": 1.5,
            "versions": {"transformers": "5.27.1"},
        }

        def check(r):
            trace.attest(r, header, "a" * 32, "mark", "sha")

        check(record)
        for field in (
            "job",
            "source",
            "study",
            "device",
            "inputs",
            "unchanged",
            "model_sha",
            "parameters",
            "context_sha",
            "hardware",
            "plan",
            "outputs",
        ):
            with self.assertRaises(ValueError):
                check(record | {field: "bad"})
