import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import reasoning_direct_forward as forward
from reasoning_direct_resume import projection
from reasoning_direct_store import digest


class ForwardPrefix(unittest.TestCase):
    def setUp(self):
        self.history = [
            {"status": "interrupted", "wall_s": None, "result": None},
            {"status": "timeout", "wall_s": 16.0, "result": None},
        ]
        rows = [
            {"index": i, "key": str(i), "clip": "synthetic", "view": "raw", "arm": "brief", "length": 5}
            for i in range(96)
        ]
        self.journal = Mock(context_id="synthetic", rows=rows)
        self.journal.replay.return_value = self.history
        self.journal.paths.side_effect = lambda i: (f"marker-{i}", f"receipt-{i}")
        hashes = patch.object(forward, "file_hash", side_effect=lambda name: name)
        hashes.start()
        self.addCleanup(hashes.stop)
        self.audit = {
            "phase": "dev", "context": "synthetic", "deadline_s": 16, "next_unsent_index": 2,
            "unsent": 94, "prefix_sha256": digest(projection(self.journal, self.history)),
            "suffix_sha256": digest(rows[2:]),
            "prefix": [entry | {"index": i, "marker_sha256": f"marker-{i}", "receipt_sha256": f"receipt-{i}"}
                       for i, entry in enumerate(self.history)],
        }

    def test_only_indices_two_through_ninety_five_without_recovery(self):
        self.assertEqual(forward.unsent(self.journal, self.audit), range(2, 96))
        self.journal.replay.assert_called_once_with()
        self.journal.start.assert_not_called()
        self.journal.finish.assert_not_called()

    def test_complete_chain_is_required_before_returning_any_index(self):
        headroom = Mock()
        runtime = Mock()
        runtime.verify_pin.return_value = "runtime"
        study = Mock()
        authorization = forward.AUTHORIZATION
        study.public.side_effect = lambda name: name
        audit = self.audit | {"authorization_sha256": authorization, "receipt_sha256": authorization + "_stop",
                              "runtime_sha256": "runtime"}
        with (
            patch.dict(sys.modules, {"reasoning_direct_headroom": headroom, "reasoning_direct_runtime": runtime}),
            patch.object(forward, "committed"),
            patch.object(forward, "AUDIT_SHA256", authorization + "_audit"),
            patch.object(forward, "read", return_value=audit),
            patch.object(forward, "inputs", return_value=(self.journal, {})),
            patch.object(forward, "first_receipt") as first,
        ):
            self.assertEqual(forward.verified_suffix(study), (self.journal, range(2, 96)))
            first.assert_called_once_with(self.journal, {})
            for key in ("authorization_sha256", "receipt_sha256", "runtime_sha256"):
                with patch.dict(audit, {key: "changed"}), self.assertRaises(ValueError):
                    forward.verified_suffix(study)

    def test_partial_changed_and_already_extended_prefixes_are_rejected(self):
        for history in ([], self.history[:1], self.history[::-1], self.history * 2):
            self.journal.replay.return_value = history
            with self.subTest(history=history), self.assertRaises(ValueError):
                forward.unsent(self.journal, self.audit)
        self.journal.replay.side_effect = ValueError("incomplete")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            forward.unsent(self.journal, self.audit)
        self.journal.finish.assert_not_called()

    def test_raw_pins_cannot_be_replaced_even_with_the_same_projection(self):
        for pin in self.audit["prefix"]:
            for key in ("marker_sha256", "receipt_sha256"):
                with patch.dict(pin, {key: "changed"}), self.assertRaises(ValueError):
                    forward.unsent(self.journal, self.audit)

    def test_envelope_and_positions_are_bound(self):
        for key in ("context", "phase", "deadline_s", "unsent", "next_unsent_index", "prefix_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                forward.unsent(self.journal, self.audit | {key: "changed"})
        for index in (0, 1, 2, 95):
            with patch.dict(self.journal.rows[index], {"length": 6}), self.assertRaises(ValueError):
                forward.unsent(self.journal, self.audit)

    def test_progress_can_check_the_first_two_without_reauthorizing(self):
        extended = self.history + [self.history[0]]
        forward.verify_prefix(self.journal, self.audit, extended)
        self.journal.replay.return_value = extended
        with self.assertRaisesRegex(ValueError, "already exists"):
            forward.unsent(self.journal, self.audit)
