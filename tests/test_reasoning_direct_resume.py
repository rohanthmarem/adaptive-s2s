import json
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_direct_records import Journal
from reasoning_direct_resume import AUTHORIZATION, END, INTERRUPTED, START, projection, seal_progress, verify_start, window
from reasoning_direct_store import Study, digest, file_hash, read, save


class ResumeOnlyUnsent(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.study = Study(base / "out", base / "reports")
        rows = [
            {"index": idx, "key": str(idx), "clip": "a", "view": "raw", "arm": "voice",
             "length": 5, "status": "ready"} for idx in range(96)
        ]
        self.journal = Journal(self.study.root / "rows", "valid", rows)
        self.journal.start(0)
        self.journal.finish(0, "interrupted", None)
        marker, receipt = self.journal.paths(0)
        self.rules = {
            "context": "valid", "first_marker_sha256": file_hash(marker), "first_receipt_sha256": file_hash(receipt),
            "suffix_sha256": digest(rows[1:]),
        }

    def test_only_approved_window(self):
        window("dev", START, END)
        for args in (
            ("blind", START, END), ("dev", START - timedelta(seconds=1), END),
            ("dev", START, END + timedelta(seconds=1)), ("dev", END, END),
        ):
            with self.assertRaises(ValueError):
                window(*args)

    def test_resuming_never_reuses_an_interrupted_or_finished_attempt(self):
        verify_start(self.journal, self.rules)
        self.journal.start(1)
        with self.assertRaises(ValueError):
            verify_start(self.journal, self.rules)
        self.journal.finish(1, "timeout", 16)
        with self.assertRaises(ValueError):
            verify_start(self.journal, self.rules)
        self.assertEqual(self.journal.replay()[0], INTERRUPTED)

    def test_even_one_changed_unsent_request_or_prior_receipt_blocks_launch(self):
        for key in self.rules:
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_start(self.journal, self.rules | {key: "changed"})
        self.journal.rows[-1]["length"] += 1
        with self.assertRaises(ValueError):
            verify_start(self.journal, self.rules)

    def test_projection_does_not_fabricate_unsent_rows(self):
        first = projection(self.journal, self.journal.replay())
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]["status"], "interrupted")
        self.assertIsNone(first[0]["wall_s"])
        self.assertIsNone(first[0]["result"])
        with self.assertRaises(ValueError):
            projection(self.journal, [{"status": "ok"}])

    def record_run(self, complete):
        path = self.study.public(AUTHORIZATION)
        save(path, self.rules)
        run = {"authorization_sha256": file_hash(path), "phase": "dev", "context": "valid",
               "children": [], "ok": complete, "end": END.isoformat()}
        target = self.study.root / "native_runs.jsonl"
        target.write_text(json.dumps(run) + "\n")
        with (
            patch("reasoning_direct_headroom.verify_inputs"),
            patch("builtins.print"),
            patch("reasoning_direct_resume.inputs", return_value=(self.journal, self.rules)),
        ):
            seal_progress(self.study)
            seal_progress(self.study)

    def test_partial_receipt_keeps_missing_result_and_never_seals_predictions(self):
        self.journal.start(1)
        self.record_run(False)
        summary = read(self.study.public(AUTHORIZATION + "_stop"))
        self.assertEqual(summary["unsent"], 94)
        self.assertEqual(summary["status"], {"interrupted": 2})
        self.assertFalse(summary["activation_computed"])
        self.assertFalse(self.study.local("dev_predictions").exists())

    def test_digest_precedes_activation_and_covers_all_scheduled_rows(self):
        history = [INTERRUPTED] + [{"status": "timeout", "result": None, "wall_s": 16}] * 95
        with patch.object(self.journal, "replay", return_value=history):
            self.record_run(True)
        lock = read(self.study.public("dev_receipts"))
        self.assertEqual(lock["unsent"], 0)
        self.assertEqual(lock["predictions_sha256"], file_hash(self.study.local("dev_predictions")))
        self.assertEqual(lock["attempts"], 96)
        self.assertFalse(lock["activation_computed"])
        self.assertFalse(self.study.public("dev_predictions").exists())
