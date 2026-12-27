import io
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack, nullcontext, redirect_stdout
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import reasoning_direct_framed as runner
from reasoning_direct_fifo_probe import synthetic
from reasoning_direct_headroom import Headroom
from reasoning_direct_native import Expired
from reasoning_direct_records import Journal
from reasoning_direct_store import Study, digest, read


class ForwardDispatch(unittest.TestCase):
    def setUp(self):
        stack = self.stack = ExitStack()
        self.addCleanup(stack.close)
        base = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.study = Study(base, base / "reports")
        rows = [synthetic(i, 6 + i, 2, i % 2 == 0) | {
            "length": 6 + i, "key": str(i), "clip": "fake", "view": "raw", "arm": "test",
        } for i in range(96)]
        self.journal = Journal(base / "dev" / "rows", "context", rows)
        for i, entry in enumerate(runner.PREFIX):
            self.journal.start(i)
            self.journal.finish(i, entry["status"], entry["wall_s"])
        self.attempts = []
        self.crash = {}
        self.sessions = []
        self.headroom = Headroom("fake")
        self.watch = Mock(record={"max_swap_growth_mib": 0, "startup_s": [], "ok": False})
        self.server = stack.enter_context(patch.object(runner, "local_server", side_effect=self.open_server))
        self.preflight = stack.enter_context(patch.object(runner, "preflight"))
        self.stable = stack.enter_context(patch.object(runner, "stable"))
        stack.enter_context(patch.object(runner, "Monitor", return_value=self.watch))
        stack.enter_context(patch.object(runner, "verified_paths", return_value=()))
        stack.enter_context(patch.object(runner, "isolated", return_value=["never"]))
        stack.enter_context(patch.object(runner, "competing", return_value=False))
        stack.enter_context(patch.object(runner, "FramedLink", side_effect=self.link))
        stack.enter_context(redirect_stdout(io.StringIO()))

    def open_server(self, *_):
        return nullcontext(Mock(pid=9000 + len(self.sessions), poll=Mock(return_value=-15)))

    def link(self, *_):
        session = []
        self.sessions.append(session)

        def exchange(row, check):
            i = row["index"]
            self.attempts.append(i)
            session.append(i)
            failure = self.crash.get(i)
            if isinstance(failure, Exception):
                raise failure
            reply = {
                "status": "ok", "index": i, "text": "Synthetic.", "generated": 2 if i % 2 == 0 else 4,
                "speech_count": 1, "private_count": 0, "private_blocks": 0,
                "prime_s": 0.01, "prefill_s": 0.02, "total_s": 0.05,
            }
            return reply | (failure or {}), 0.06

        return Mock(exchange=exchange)

    def dispatch(self, positions=range(2, 96)):
        runner.run(self.study, self.journal, positions, time.monotonic() + 500, self.headroom, "pin")

    def test_only_the_original_ninety_four_are_ever_dispatched(self):
        self.dispatch()
        self.assertEqual(self.sessions, [list(range(2, 96))])
        self.assertEqual(self.journal.replay()[:2], runner.PREFIX)
        with self.assertRaises(ValueError):
            self.dispatch()
        self.assertEqual(len(self.attempts), 94)
        self.assertFalse(self.journal.paths(96)[0].exists())

    def test_timeouts_need_a_fresh_child_and_never_replay_or_issue_an_extra_packet(self):
        self.crash = {2: Expired(), 95: Expired()}
        self.dispatch()
        self.assertEqual(self.sessions, [[2], list(range(3, 96))])
        self.stable.assert_called_once_with(self.watch)
        self.assertEqual(self.server.call_count, 2)
        history = self.journal.replay()
        for i in (2, 95):
            self.assertEqual(history[i], runner.PREFIX[1])
        self.assertEqual(history[:2], runner.PREFIX)
        self.assertEqual(len(history), 96)

    def test_failed_requalification_consumes_no_next_row(self):
        self.crash = {2: Expired()}
        self.stable.side_effect = ValueError("guard")
        with self.assertRaisesRegex(ValueError, "guard"):
            self.dispatch()
        self.assertEqual(self.sessions, [[2]])
        self.assertEqual(len(self.journal.replay()), 3)

    def test_misindexed_reply_leaves_a_terminal_interruption_and_blocks_reentry(self):
        self.crash = {3: {"index": 4}}
        with self.assertRaisesRegex(ValueError, "Wrong native result"):
            self.dispatch()
        with self.assertRaisesRegex(ValueError, "Partial"):
            self.dispatch()
        self.assertEqual(self.sessions, [[2, 3]])
        self.assertEqual(self.journal.replay(recover=True)[3], runner.PREFIX[0])
        with self.assertRaises(ValueError):
            self.dispatch()
        self.assertFalse(self.journal.paths(4)[0].exists())

    def test_gate_malformed_is_a_failure_and_never_a_resend(self):
        self.crash = {95: {"status": "malformed", "text": "", "speech_count": 0}}
        self.dispatch()
        self.assertEqual(self.journal.replay()[-1]["status"], "malformed")
        self.assertEqual(self.attempts, list(range(2, 96)))

    def test_shrunken_or_extended_ranges_fail_before_preflight(self):
        for indices in (range(1, 96), range(3, 96), range(2, 97)):
            with self.assertRaises(ValueError):
                self.dispatch(indices)
        self.preflight.assert_not_called()
        self.server.assert_not_called()

    def test_both_wire_positions_of_all_rows_are_proved_before_launch(self):
        proof = runner.wire_proof(self.journal.rows)
        self.assertEqual((proof["rows"], proof["comparisons"]), (96, 192))
        original = runner.frame

        def tamper(message, sent):
            if message.startswith(b"95 ") and sent == 4096:
                message = b"94 " + message[3:]
            return original(message, sent)

        with patch.object(runner, "frame", side_effect=tamper), self.assertRaisesRegex(ValueError, "TML"):
            self.dispatch()
        self.preflight.assert_not_called()

    def test_window_and_phase_are_fixed(self):
        runner.window(runner.START, runner.END)
        for args in ((runner.START - timedelta(seconds=1), runner.END), (runner.END, runner.END),
                     (runner.START, runner.END + timedelta(seconds=1))):
            with self.assertRaises(ValueError):
                runner.window(*args)

    def test_receipt_must_be_committed_before_the_activation_check(self):
        self.dispatch()
        self.stack.enter_context(patch.object(runner, "context", return_value=((), self.journal.context_id)))
        self.stack.enter_context(patch.object(Study, "load", return_value=self.journal.rows))
        self.stack.enter_context(patch.object(runner, "registration", return_value=("fake", "pin")))
        self.stack.enter_context(patch.object(runner, "verify_prefix"))
        self.stack.enter_context(patch.object(runner, "read", side_effect=lambda p: {} if "audit" in p.name else read(p)))
        predict = self.stack.enter_context(patch.object(runner, "predictions"))
        runner.receipt(self.study, False)
        receipt = read(self.study.public("dev_receipts"))
        self.assertEqual(receipt["attempts"], 96)
        self.assertEqual(receipt["status"], {"interrupted": 1, "timeout": 1, "ok": 94})
        self.assertEqual(receipt["predictions_sha256"], digest(read(self.study.local("dev_predictions"))))
        self.assertFalse(receipt["activation_computed"])
        with patch.object(runner, "committed", side_effect=ValueError("uncommitted")), self.assertRaises(ValueError):
            runner.receipt(self.study, True)
        predict.assert_not_called()
        with patch.object(runner, "committed"):
            runner.receipt(self.study, True)
        predict.assert_called_once_with(self.study, "dev")
