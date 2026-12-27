import inspect
import io
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack, nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import reasoning_direct_native as native
import reasoning_direct_runtime as candidate
from reasoning_direct_headroom import Headroom
from reasoning_direct_resume import INTERRUPTED
from reasoning_direct_store import ROOT, Study, file_hash, read, save


class VerifiedStartup(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.study = Study(root, root)
        self.events = []
        self.headroom = Headroom("window")
        self.watch = Mock(headroom=self.headroom, record={"max_swap_growth_mib": 0, "startup_s": []})
        self.watch.check.side_effect = self.check
        self.digest = self.stack.enter_context(patch.object(candidate, "runtime", side_effect=self.verify))
        self.wait = self.stack.enter_context(patch.object(native.time, "sleep"))
        self.stack.enter_context(patch.object(candidate.fcntl, "F_NOCACHE", 48, create=True))

    def check(self, proc=None, launching=False):
        self.events.append("launch" if launching else "live")

    def verify(self):
        self.events.append("digest")
        return ("binary", "model", "adapter")

    def test_original_runtime_is_called_once_before_all_stability_samples(self):
        self.assertEqual(candidate.verified_paths(self.watch), ("binary", "model", "adapter"))
        self.assertEqual(self.events, ["launch", "digest"] + ["launch"] * 25)
        self.assertEqual([call.args for call in self.wait.call_args_list], [(0.25,)] * 24)
        self.assertGreaterEqual(self.watch.record["verification_s"], 0)

    def test_failure_before_hash_blocks_asset_access(self):
        self.watch.check.side_effect = ValueError("launch floor")
        with self.assertRaisesRegex(ValueError, "launch floor"):
            candidate.verified_paths(self.watch)
        self.digest.assert_not_called()

    def test_mismatched_digest_stops_before_stability(self):
        self.digest.side_effect = ValueError("digest mismatch")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            candidate.verified_paths(self.watch)
        self.assertEqual(self.events, ["launch"])
        self.wait.assert_not_called()

    def test_hashing_does_not_reset_swap_baseline(self):
        def grow():
            self.watch.record["max_swap_growth_mib"] = 0.01
            return self.verify()

        self.digest.side_effect = grow
        with self.assertRaisesRegex(ValueError, "Unstable swap"):
            candidate.verified_paths(self.watch)
        self.assertEqual(self.events, ["launch", "digest", "launch"])

    def test_new_window_must_bind_helper_and_existing_receipts(self):
        path = self.study.public("dev_runtime")
        journal = {name: str(i) for i, name in enumerate(candidate.JOURNAL)}
        helpers = {"build_decode_native": "sealed"}
        save(path, {"sources": helpers, "journal": journal})
        authorized = journal | {"runtime_sha256": file_hash(path)}
        with patch.object(candidate, "committed"), patch.object(candidate, "sources", return_value=helpers) as sources:
            self.assertEqual(candidate.verify_pin(self.study, authorized), file_hash(path))
            for rules in (journal, authorized | {"runtime_sha256": "other"}):
                with self.assertRaisesRegex(ValueError, "new development window"):
                    candidate.verify_pin(self.study, rules)
            for key in candidate.JOURNAL:
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "journal changed"):
                    candidate.verify_pin(self.study, authorized | {key: "changed"})
            sources.return_value = {"build_decode_native": "unverified"}
            with self.assertRaisesRegex(ValueError, "guard changed"):
                candidate.verify_pin(self.study, authorized)

    def test_pin_preserves_the_previous_journal_and_issues_no_window(self):
        study = Study()
        manifest = read(study.public("dev_runtime"))
        previous = read(study.public("dev_resume_1823"))
        self.assertEqual(manifest["journal"], {key: previous[key] for key in candidate.JOURNAL})
        self.assertEqual(manifest["sources"], candidate.sources())
        self.assertEqual(manifest["minimum_launch_seconds"], candidate.MIN_START_SECONDS)
        self.assertEqual(manifest["test_sha256"], file_hash(ROOT / "tests/test_reasoning_direct_runtime.py"))
        self.assertIsNone(manifest["authorized_window"])
        for key in ("native", "headroom", "records"):
            self.assertEqual(manifest["sources"]["reasoning_direct_" + key], previous["code"][key])
        with patch.object(candidate, "committed"), self.assertRaisesRegex(ValueError, "new development window"):
            candidate.verify_pin(study, previous)

    def test_dispatch_and_teardown_match_frozen_runner(self):
        old = inspect.getsource(native.run).split("while index < len(rows)", 1)[1]
        new = inspect.getsource(candidate.run).split("while index < len(rows)", 1)[1]
        self.assertEqual(old, new)
        self.assertIs(candidate.execute_one, native.execute_one)
        self.assertIs(candidate.stable, native.stable)
        self.assertIs(candidate.Monitor, native.Monitor)

    def simulate(self, remaining=400, history=None):
        self.journal = Mock(context_id="unchanged", rows=[{"index": i, "status": "ready"} for i in range(96)])
        self.journal.replay.return_value = [INTERRUPTED] if history is None else history
        self.child = Mock(pid=77)
        self.child.poll.return_value = -15
        server = patch.object(candidate, "local_server", return_value=nullcontext(self.child))
        self.server = self.stack.enter_context(server)
        self.stack.enter_context(patch.object(candidate, "isolated", return_value=["never-run"]))
        self.stack.enter_context(patch.object(candidate, "Monitor", return_value=self.watch))
        self.stack.enter_context(patch.object(candidate, "preflight"))
        self.stack.enter_context(patch.object(candidate, "competing", return_value=False))
        self.stack.enter_context(redirect_stdout(io.StringIO()))
        link = Mock()
        link.exchange.side_effect = lambda row, check: ({"status": "ok"}, 0.1)
        self.stack.enter_context(patch.object(candidate, "Link", return_value=link))
        candidate.run(self.study, self.journal, native.time.monotonic() + remaining, self.headroom, "pinned")

    def test_outside_slot_cannot_enter_preflight(self):
        with patch.object(candidate, "verify_inputs") as probe, self.assertRaises(ValueError):
            candidate.launch(self.study, candidate.datetime(2025, 1, 1, tzinfo=candidate.UTC))
        probe.assert_not_called()

    def test_interrupted_first_row_is_mandatory(self):
        for history in ([], [INTERRUPTED, INTERRUPTED], [{"status": "ok"}]):
            with self.subTest(history=history), self.assertRaisesRegex(ValueError, "95 unsent"):
                self.simulate(history=history)
            self.digest.assert_not_called()
            self.server.assert_not_called()

    def test_short_window_does_not_touch_assets(self):
        with self.assertRaisesRegex(ValueError, "window for initialization"):
            self.simulate(remaining=294)
        self.digest.assert_not_called()
        self.server.assert_not_called()

    def test_verification_consuming_launch_budget_cannot_dispatch(self):
        clock = Mock()
        now = native.time.monotonic()
        clock.monotonic.side_effect = [now, now, now + 6, now + 12]
        with patch.object(candidate, "time", clock), self.assertRaisesRegex(ValueError, "window after verification"):
            self.simulate(remaining=300)
        self.server.assert_not_called()
        self.journal.start.assert_not_called()

    def test_simulated_dispatch_starts_at_one_without_replaying_zero(self):
        self.simulate()
        self.server.assert_called_once()
        self.assertEqual(self.events, ["launch", "digest"] + ["launch"] * 26 + ["live"] * 95)
        self.assertEqual([call.args[0] for call in self.journal.start.call_args_list], list(range(1, 96)))
        self.assertEqual(self.journal.finish.call_count, 95)
        record = json.loads((self.study.root / "native_runs.jsonl").read_text())
        self.assertEqual((record["start_index"], record["stop_index"]), (1, 96))
        self.assertEqual(record["runtime_sha256"], "pinned")
        self.assertEqual(record["authorization_sha256"], "window")
        self.assertEqual(record["context"], "unchanged")

    def test_post_digest_launch_floor_blocks_dispatch(self):
        self.watch.check.side_effect = [None] * 26 + [ValueError("post-check floor")]
        with self.assertRaisesRegex(ValueError, "post-check floor"):
            self.simulate()
        self.server.assert_not_called()
        self.journal.start.assert_not_called()
        self.assertEqual(self.headroom.children, [])
