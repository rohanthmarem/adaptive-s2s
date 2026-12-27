import json
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import patch

from scripts import policy_confidence_audit as audit
from scripts import policy_confidence_capture as capture
from scripts import policy_confidence_decode as decode
from scripts import policy_confidence_ledger as ledger
from scripts import policy_confidence_panel as panel
from scripts import policy_confidence_resume as recovery
from scripts import policy_confidence_score as score


def reply():
    return dict(answer="visible", first=0.9, minimum=-0.2, content_tokens=1, output_tokens=2, prompt_tokens=54)


class Continuation(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        design = panel.read(panel.DESIGN)
        design["selection"]["dev"] = 4
        for module, name, value in (
            (panel, "LOCAL", self.root),
            (panel, "DESIGN", self.root / "design.json"),
            (ledger, "RECEIPTS", {s: self.root / f"{s}.json" for s in ledger.RECEIPTS}),
            (ledger, "SERVER", self.root / "server.json"),
            (ledger, "RESTART", self.root / "resumption.json"),
            (ledger, "CALIBRATION", self.root / "calibration.json"),
            (ledger, "DECISIONS", self.root / "decisions.json"),
            (ledger, "DEV_CHECK", self.root / "validation.json"),
            (audit, "DEV_CHECK", self.root / "validation.json"),
        ):
            stack.enter_context(patch.object(module, name, value))
        panel.freeze(panel.DESIGN, design)
        clips = [{"key": str(i), "wav": f"w{i}", "split": "dev" if i < 4 else "test"} for i in range(6)]
        stack.enter_context(patch.object(panel, "manifest", return_value=clips))
        stack.enter_context(patch.object(ledger, "systems", return_value={"literal": "a", "factual": "b"}))
        rows = [capture.row(c, f"toy case {i}" if i != 2 else "", "toy", "ok") for i, c in enumerate(clips)]
        ledger.output("capture", rows)
        self.planned = [r.body for r in ledger.jobs("dev") if r.body]
        self.probes = []
        self.calls = []
        self.failure = None
        self.on_request = None
        self.identity = {"build": "a", "markers": panel.digest(panel.packed({"marker": 1}))}
        self.client = stack.enter_context(patch.object(decode, "LocalServer")).return_value
        self.client.markers.return_value = {"marker": 1}
        self.client.query.return_value = {"status": "ok"}
        stack.enter_context(patch.object(decode, "handshake", side_effect=lambda *_: self.identity))
        stack.enter_context(patch.object(decode, "complete", side_effect=self.generate))
        stack.enter_context(patch.object(score, "labels", side_effect=AssertionError("Unexpected labels")))

    def generate(self, client, message, *args):
        if "toy case" not in message:
            self.probes.append(message)
            return reply()
        self.calls.append(message)
        if len(self.calls) == self.on_request:
            raise self.failure
        return reply()

    def start(self, resume=False):
        decode.run("dev", 18094, time.time() + 240, resume=resume)

    def interrupted(self, error):
        self.failure = error
        self.on_request = 2
        with self.assertRaises((recovery.Paused, KeyboardInterrupt)):
            self.start()
        self.assertEqual(self.calls, self.planned[:2])
        self.assertFalse(ledger.RECEIPTS["dev"].exists())
        self.assertFalse(ledger.stream_path("dev").exists())

    def test_transport_failure_counts_once_and_resumes_only_untouched_suffix(self):
        self.interrupted(ConnectionResetError("private"))
        with self.assertRaises(ValueError):
            self.start()
        self.start(resume=True)
        self.assertEqual(self.calls, self.planned)
        self.assertEqual(len(self.probes), 4)
        records = ledger.read_rows("dev")
        self.assertEqual(len(records), 8)
        self.assertEqual([r["status"] for r in records].count("asr_failure"), 2)
        self.assertEqual(records[1]["status"], "decoder_failure")
        self.assertNotIn("private", json.dumps(records))
        receipt = panel.read(ledger.RECEIPTS["dev"])
        self.assertEqual(receipt["progress"], {
            "sessions": 2, "pending": 0, "requests_reserved": 6, "rows_reserved": 8,
        })
        self.assertNotIn("visible", json.dumps(receipt))
        with self.assertRaises(ValueError):
            self.start(resume=True)
        self.assertEqual(self.calls, self.planned)

    def test_aborted_inflight_reservation_becomes_an_untimed_failure(self):
        self.interrupted(KeyboardInterrupt())
        with closing(sqlite3.connect(ledger.checkpoint_path("dev"))) as db:
            self.assertEqual(recovery.status(db)["pending"], 1)
            self.assertNotIn("visible", json.dumps(recovery.status(db)))
        self.start(resume=True)
        self.assertEqual(self.calls, self.planned)
        records = ledger.read_rows("dev")
        self.assertEqual(records[1]["status"], "decoder_failure")
        self.assertIsNone(records[1]["seconds"])
        self.assertEqual(audit.timings(records)["untimed"], 1)

    def test_pre_dispatch_health_failure_does_not_consume_a_request(self):
        self.client.query.return_value = {"status": "not ready"}
        with self.assertRaises(recovery.Paused):
            self.start()
        self.assertEqual(self.calls, [])
        self.client.query.return_value = {"status": "ok"}
        self.start(resume=True)
        self.assertEqual(self.calls, self.planned)
        self.assertEqual(len(self.probes), 4)

    def test_failed_warmup_is_never_repeated_automatically(self):
        with patch.object(decode, "probe", side_effect=ConnectionError):
            with self.assertRaises(ConnectionError):
                self.start()
        with self.assertRaisesRegex(recovery.Paused, "probe"):
            self.start(resume=True)
        self.assertFalse(self.probes or self.calls)

    def test_changed_decoder_or_receipt_prevents_further_generation(self):
        self.interrupted(ConnectionError())
        self.identity["build"] = "b"
        with self.assertRaisesRegex(ValueError, "configuration"):
            self.start(resume=True)
        self.identity["build"] = "a"
        ledger.SERVER.write_text("{}")
        with self.assertRaisesRegex(ValueError, "checkpoint inputs"):
            self.start(resume=True)
        self.assertEqual(self.calls, self.planned[:2])

    def test_checksum_prefix_and_torn_record_detection(self):
        self.interrupted(ConnectionError())
        path = ledger.checkpoint_path("dev")
        original = path.read_bytes()
        for sql in (
            "UPDATE attempts SET digest='corrupt' WHERE n=0",
            "UPDATE attempts SET result=NULL,digest=NULL WHERE n=0",
            "DELETE FROM attempts WHERE n=1",
            "UPDATE attempts SET identity='other' WHERE n=0",
        ):
            with self.subTest(sql=sql):
                path.write_bytes(original)
                with closing(sqlite3.connect(path)) as db, db:
                    db.execute(sql)
                with self.assertRaises(ValueError):
                    self.start(resume=True)
                self.assertEqual(self.calls, self.planned[:2])

    def test_crash_before_receipt_can_only_republish_identical_records(self):
        publish = recovery.publish

        def crash(path, payload):
            if path == ledger.RECEIPTS["dev"]:
                raise KeyboardInterrupt
            publish(path, payload)

        with patch.object(recovery, "publish", side_effect=crash):
            with self.assertRaises(KeyboardInterrupt):
                self.start()
        stage = ledger.stream_path("dev")
        before = stage.read_bytes()
        stage.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "staged output"):
            self.start(resume=True)
        stage.write_bytes(before)
        self.start(resume=True)
        self.assertEqual(self.calls, self.planned)
        self.assertEqual(len(ledger.predictions("dev")), 8)

    def test_unvalidated_development_never_contacts_the_host_or_touches_held_jobs(self):
        with self.assertRaises(FileNotFoundError):
            decode.run("test", 18094, time.time() + 240)
        self.client.query.assert_not_called()
        self.assertFalse(ledger.checkpoint_path("test").exists())

    def test_independent_development_seal_is_bound_before_any_held_request(self):
        self.start()
        refs = {str(i): "visible" for i in range(4)}
        with patch.object(score, "official", return_value=refs):
            rule = score.development()
        measured = audit.reproduce(
            ledger.read_rows("dev"), refs,
            {r["key"]: r["disagreement"] for r in ledger.read_rows("capture") if r["key"] in refs},
            "I don't know.",
        )
        self.assertEqual(measured, rule)
        check = {
            "calibration": panel.fingerprint(ledger.CALIBRATION),
            "dev": panel.fingerprint(ledger.RECEIPTS["dev"]),
            "script": panel.fingerprint(Path(audit.__file__)),
            "questions": 4, "predictions": 8, "agreement": True,
        }
        ledger.DEV_CHECK.write_text(panel.packed(check | {"agreement": False}))
        with self.assertRaisesRegex(ValueError, "independent"):
            decode.run("test", 18094, time.time() + 300)
        self.assertEqual(self.calls, self.planned)
        ledger.DEV_CHECK.write_text(panel.packed(check))
        self.on_request, self.failure = 7, ConnectionError()
        with self.assertRaises(recovery.Paused):
            decode.run("test", 18094, time.time() + 300)
        with self.assertRaisesRegex(ValueError, "closed"):
            score.development()
        ledger.DEV_CHECK.write_text(panel.packed(check) + "\n")
        with self.assertRaisesRegex(ValueError, "checkpoint inputs"):
            decode.run("test", 18094, time.time() + 300, resume=True)
        ledger.DEV_CHECK.write_text(panel.packed(check))
        decode.run("test", 18094, time.time() + 300, resume=True)
        self.assertEqual(self.calls, self.planned + [r.body for r in ledger.jobs("test")])
        self.assertEqual(len(self.probes), 4)
        panel.freeze(ledger.DECISIONS, score.held_choices())
        self.assertEqual(set(score.verify_decisions()["first"]), {"4", "5"})

    def test_capture_upgrade_permits_only_registered_hashes_and_original_inputs(self):
        path = ledger.RECEIPTS["capture"]
        receipt = panel.read(path)
        active = receipt["implementation"].copy()
        receipt["implementation"]["old"] = "original"
        path.write_text(panel.packed(receipt))
        with self.assertRaises(ValueError):
            ledger.read_rows("capture")
        panel.freeze(ledger.RESTART, {"implementation": active, "capture_receipt": panel.fingerprint(path)})
        self.assertEqual(len(ledger.read_rows("capture")), 6)
        path.write_text(panel.packed(receipt) + "\n")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            ledger.read_rows("capture")

    def test_invalid_scalars_and_partial_results_cannot_be_preserved_as_valid(self):
        job = ledger.jobs("dev")[0]
        record = next(ledger.execute([job], lambda message: reply()))
        for edit in (
            {"first": float("nan")}, {"first": 1.1}, {"minimum": 0.2},
            {"output_tokens": False}, {"seconds": None}, {"seconds": -1},
            {"status": "decoder_failure", "answer": ""},
        ):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                ledger.validate_outputs([job], [record | edit])

    def test_no_concurrent_writer_automatic_resume_or_last_two_minutes(self):
        with recovery.exclusive(), self.assertRaises(BlockingIOError):
            self.start()
        with self.assertRaises(ValueError):
            self.start(resume=True)
        with self.assertRaises(recovery.Paused):
            decode.run("dev", 18094, time.time() + 119)
        self.assertFalse(self.calls or self.probes)
        self.start(resume=True)
        self.assertEqual(self.calls, self.planned)
        with self.assertRaises(ValueError):
            decode.cutoff("2026-12-27T18:45:00")

    def test_real_subprocess_exit_after_reservation_never_reissues_the_lost_item(self):
        child = """
import os
import sys
from pathlib import Path
from scripts import policy_confidence_panel as p, policy_confidence_ledger as l, policy_confidence_resume as r
p.LOCAL = Path(sys.argv[1])
l.RECEIPTS["dev"] = p.LOCAL / "dev.json"
jobs = [l.Request(key, "literal", key, None) for key in ("first", "second")]
with r.exclusive(), r.checkpoint("dev", jobs, resume=False) as journal:
    import time
    with journal.lease(time.time() + 2000, 1800):
        journal.dispatch(lambda: None, lambda message: os._exit(47))
"""
        proc = subprocess.run([sys.executable, "-B", "-S", "-c", child, str(self.root)],
                              timeout=5, stdin=subprocess.DEVNULL)
        self.assertEqual(proc.returncode, 47)
        jobs = [ledger.Request(key, "literal", key, None) for key in ("first", "second")]
        later = time.time() + 3600
        with recovery.exclusive(), patch.object(recovery.time, "time", return_value=later), recovery.checkpoint(
            "dev", jobs, resume=True
        ) as journal:
            self.assertGreaterEqual(journal.active_seconds(), recovery.MAX_STEP_S)
            self.assertLess(journal.active_seconds(), recovery.MAX_STEP_S + 5)
            journal.recover()
            with self.assertRaises(recovery.Paused), journal.lease(later + 2000, 80):
                self.fail("Exhausted budget")
            with journal.lease(later + 2000, 1800) as cutoff:
                self.assertLessEqual(cutoff, later + 1800 - recovery.MAX_STEP_S)
                journal.dispatch(lambda: None, lambda message: self.calls.append(message) or reply())
            self.assertEqual(self.calls, ["second"])
            self.assertEqual([r["status"] for r in journal.rows], ["decoder_failure", "ok"])
