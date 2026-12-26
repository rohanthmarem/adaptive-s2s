import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import maptask_report as report
from scripts.maptask_download import checksum
from scripts.maptask_probe import MODELS


def mock_rows():
    return [
        {
            "id": str(i),
            "act": "check" if i % 2 else "acknowledge",
            "target": i % 2,
            "next_reply": 1 - i % 2,
            "role": "g",
            "frames": 3000 + 10 * i,
            "dialogue": str(i // 2),
            "speaker": str(i // 2),
            "group": str(i // 4),
            "overlap_frames": 0,
            "text": "synthetic " + str(i // 2),
        }
        for i in range(8)
    ]


class Reporting(unittest.TestCase):
    def test_fixed_iteration_control_is_retained_and_flagged(self):
        stats = {"iterations": 200, "objective": 75.2, "max_abs_gradient": 0.07, "success": False}
        self.assertTrue(report.hit_iteration_limit(stats))
        self.assertFalse(report.hit_iteration_limit({**stats, "success": True}))
        for field, value in (
            ("iterations", 199),
            ("iterations", 201),
            ("objective", float("inf")),
            ("max_abs_gradient", float("nan")),
        ):
            with self.assertRaises(ValueError):
                report.hit_iteration_limit({**stats, field: value})

    def test_summary_encoding_preserves_numeric_arrays_and_escapes(self):
        data = {"arrays": [[1, None, -0.25, 1e-8], ["[\n1.5]", "x"]]}
        encoded = report.encode(data)
        self.assertEqual(json.loads(encoded), data)
        self.assertIn(b"[1, null, -0.25, 1e-08]", encoded)

    def test_freeze_rejects_changed_coefficients(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(report, "DIR", Path(tmp)),
            patch.object(report, "corpus", return_value={}),
        ):
            (Path(tmp) / "maptask_corpus.json").write_bytes(report.encode({}))
            dev = {"coefficients": {"test": "one"}, "frontend": "old"}
            test = {"coefficients": {"test": "two"}, "frontend": "old"}
            with (
                patch.object(report, "partition_lock", side_effect=[dev, test]),
                self.assertRaisesRegex(ValueError, "development fits"),
            ):
                report.make_lock()
            with patch.object(report, "partition_lock", side_effect=[dev, dev]):
                result = report.make_lock()
                self.assertEqual(result["dev"], result["test"])
                self.assertIn("probe", result["source"])

    def test_registered_models_and_decision(self):
        self.assertEqual(MODELS, report.MODELS)
        rows = mock_rows()
        scores = {model: {r["id"]: 0.0 for r in rows} for model in MODELS}
        scores[report.MAIN] = {r["id"]: 1 if r["target"] else -1 for r in rows}
        results = {
            task: report.assessment(rows, task, scores, ["synthetic 2", "synthetic 0"])
            for task in report.TASKS
        }
        summary = report.compact(results)
        self.assertTrue(summary["decision"]["passes"])
        m = summary["results"]["target"]["matched"]
        self.assertEqual(m["primary"]["models"][report.BASE], [0.5, 0, 0, 4])
        self.assertEqual(m["primary"]["models"][report.MAIN], [1, 4, 0, 0])
        self.assertEqual(m["omit_top_2"]["pairs"], 2)
        self.assertEqual(m["omit_top_1"]["pairs"], 3)
        self.assertEqual(m["duration"]["speaker"]["delta"], 0.5)
        self.assertNotIn("synthetic", json.dumps(summary))
        self.assertEqual(summary["results"]["next_reply"]["matched"]["primary"]["models"][report.MAIN][2], 4)
        self.assertFalse(any(report.decision({}, {}).values()))
        self.assertFalse(
            any(
                report.decision(
                    {"speaker_vs_baseline": {"ci95": [0, 0.2]}}, {"speaker_vs_baseline": {"delta": 0}}
                ).values()
            )
        )

    def test_predictions_reject_wrong_ids_missing_values_and_bad_hash(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(report, "PROBES", Path(tmp)):
            path = Path(tmp) / "test" / "target" / "role.json"
            path.parent.mkdir(parents=True)
            item = {"part": "test", "task": "target", "model": "role", "scores": {"a": 1.2, "b": 1}}
            path.write_bytes(report.encode(item))
            digest = checksum(path)
            self.assertEqual(report.predictions("test", "target", "role", ["a", "b"], digest), item)
            with self.assertRaises(ValueError):
                report.predictions("test", "target", "role", ["b", "a"])
            for bad in ({"a": 2}, {"a": 1, "b": float("inf")}, {"a": True, "b": 0}):
                path.write_text(json.dumps({**item, "scores": bad}))
                with self.assertRaises(ValueError):
                    report.predictions("test", "target", "role", ["a", "b"])
                with self.assertRaises(ValueError):
                    report.predictions("test", "target", "role", ["a", "b"], digest)

    def test_invalid_lock_fails_before_label_read(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(report, "LOCK", Path(tmp) / "lock.json"),
            patch.object(report, "WORK", Path(tmp)),
        ):
            report.LOCK.write_bytes(report.encode({"test": "old"}))
            with self.assertRaisesRegex(ValueError, "explicit prediction lock"):
                report.test_rows(None)
            with self.assertRaisesRegex(ValueError, "Fingerprint"):
                report.test_rows("not-a-digest")
            with (
                patch.object(report, "make_lock", return_value={"test": "new"}),
                self.assertRaisesRegex(ValueError, "changed"),
            ):
                report.test_rows(checksum(report.LOCK))

    def test_join_requires_complete_ordered_outcomes(self):
        row = {"id": "one", "text": "test"}
        label = {
            "id": "one",
            "act": "check",
            "target": 1,
            "next_act": None,
            "next_reply": None,
            "next_status": "last",
        }
        good = (json.dumps(label) + "\n").encode()
        self.assertEqual(report.join_labels([row], good), [{**row, **label}])
        with self.assertRaises(ValueError):
            report.join_labels([{**row, "target": 1}], good)
        for data in (b"", good + good, good.replace(b"one", b"two"), good.replace(b"target", b"bad")):
            with self.assertRaises(ValueError):
                report.join_labels([row], data)
