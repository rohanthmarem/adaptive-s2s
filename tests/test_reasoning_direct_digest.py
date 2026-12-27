import fcntl
import hashlib
import io
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import reasoning_direct_digest as candidate
import reasoning_direct_framed as framed
from reasoning_direct_fifo_probe import synthetic
from reasoning_direct_store import Study, read


class DescriptorControls(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "darwin", "macOS file advice")
    def test_actual_darwin_controls_on_small_synthetic_regular_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic"
            data = b"x" * candidate.BUFFER_BYTES + b"tail"
            path.write_bytes(data)
            asset = candidate.Asset("fixture", path, hashlib.sha256(data).hexdigest())
            sample = Mock()
            candidate.verify_assets((asset,), sample)
            sample.assert_called_once_with("fixture", len(data))
            self.assertEqual(path.read_bytes(), data)

    def test_darwin_file_advice_is_descriptor_local_and_mandatory(self):
        with (
            patch.object(candidate.sys, "platform", "darwin"),
            patch.object(fcntl, "F_NOCACHE", 48, create=True),
            patch.object(fcntl, "fcntl") as advise,
        ):
            candidate.uncached(12)
            self.assertEqual(advise.call_args_list, [call(12, 48, 1), call(12, 45, 0)])
            advise.side_effect = [0, OSError("unsupported")]
            with self.assertRaisesRegex(OSError, "unsupported"):
                candidate.uncached(13)

    def test_assets_are_exactly_the_frozen_executable_seven_libraries_adapter_and_model(self):
        spec = read(Study().public("dev_runtime"))["files_checked_by_native_runtime"]
        assets = candidate.pinned_assets()
        self.assertEqual(len(assets), 10)
        self.assertEqual({a.name: a.sha256 for a in assets},
                         {k: v for k, v in spec.items() if k != "libraries"} | spec["libraries"])
        self.assertEqual({a.name for a in assets if a.alias}, set(spec["libraries"]))
        self.assertEqual([a.name for a in assets[-2:]], ["adapter", "model"])


class ReadOnlyVerification(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.folder = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.assets = tuple(self.fixture(name, data) for name, data in (
            ("executable", b"e"), ("llama", b"library"), ("adapter", b"adapter"),
            ("model", bytes(range(251)) * 86),
        ))
        self.watch = Mock(headroom=SimpleNamespace(children=[]), record={"max_swap_growth_mib": 0})
        self.fds = []
        self.advice = self.stack.enter_context(patch.object(candidate, "uncached", side_effect=self.note_fd))
        self.plan = self.stack.enter_context(patch.object(candidate, "pinned_assets", return_value=self.assets))
        self.stack.enter_context(patch.object(candidate, "footprint", return_value={"self_rss_mib": 1}))
        self.stack.enter_context(patch.object(candidate, "BUFFER_BYTES", 4096))
        self.stack.enter_context(patch.object(candidate, "CHECKPOINT_BYTES", 8192))
        self.sleep = self.stack.enter_context(patch("reasoning_direct_native.time.sleep"))

    def fixture(self, name, data):
        path = self.folder / name
        path.write_bytes(data)
        alias = None
        if name == "llama":
            alias = self.folder / "unversioned"
            alias.symlink_to(path)
        return candidate.Asset(name, path, hashlib.sha256(data).hexdigest(), alias)

    def note_fd(self, fd):
        self.assertEqual(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE, os.O_RDONLY)
        self.assertFalse(os.get_inheritable(fd))
        self.fds.append(fd)

    def assert_closed(self):
        for fd in set(self.fds):
            with self.assertRaises(OSError):
                os.fstat(fd)

    def test_all_files_share_one_buffer_released_before_original_stability_samples(self):
        events = []

        def check(*, launching):
            self.assertTrue(launching)
            events.append(len(self.watch.record["verification_io"]))

        self.watch.check.side_effect = check
        with patch.object(candidate, "verify_asset", wraps=candidate.verify_asset) as verify:
            paths = candidate.verified_paths(self.watch)
        self.assertEqual(paths, tuple(self.assets[i].path for i in (0, 3, 2)))
        self.assertEqual(self.advice.call_count, len(self.assets))
        views = [args.args[1] for args in verify.call_args_list]
        self.assertTrue(all(view is views[0] for view in views))
        with self.assertRaises(ValueError):
            _ = views[0].nbytes
        self.assert_closed()
        samples = self.watch.record["verification_io"]
        self.assertEqual([s["offset"] for s in samples if s["asset"] == "model"], [8192, 16384, 21586])
        self.assertEqual(events, list(range(1, len(samples) + 1)) + [len(samples)] * 25)
        self.assertEqual(self.sleep.call_args_list, [call(0.25)] * 24)

    def test_corruption_in_middle_or_partial_final_block_stops_without_returning_paths(self):
        model = self.assets[-1].path
        source = model.read_bytes()
        for offset in (0, 9000, len(source) - 1):
            model.write_bytes(source[:offset] + bytes([source[offset] ^ 1]) + source[offset + 1:])
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "SHA256 mismatch for model"):
                candidate.verified_paths(self.watch)
            self.assert_closed()
        self.sleep.assert_not_called()

    def test_mid_read_truncation_cannot_hash_just_a_prefix(self):
        def truncate(name, offset):
            if name == "model" and offset == 8192:
                self.assets[-1].path.write_bytes(b"short")

        with self.assertRaisesRegex(ValueError, "Unstable read"):
            candidate.verify_assets(self.assets, truncate)
        self.assert_closed()

    def test_alias_change_during_stability_is_a_failure_even_for_equal_bytes(self):
        library = self.assets[1]
        duplicate = self.fixture("copy", b"library")

        def replace(_):
            library.alias.unlink()
            library.alias.symlink_to(duplicate.path)

        with patch.object(candidate, "stable", side_effect=replace), self.assertRaisesRegex(ValueError, "alias"):
            candidate.verified_paths(self.watch)
        self.assert_closed()

    def test_advice_failure_closes_the_descriptor_without_falling_back(self):
        def fail(fd):
            self.note_fd(fd)
            raise OSError("advice failed")

        self.advice.side_effect = fail
        with self.assertRaisesRegex(OSError, "advice failed"):
            candidate.verified_paths(self.watch)
        self.assertEqual(len(self.fds), 1)
        self.assert_closed()
        self.sleep.assert_not_called()

    def test_guard_failure_midway_retains_the_exact_asset_and_offset(self):
        def fail(*, launching):
            if self.watch.record["verification_io"][-1]["offset"] == 8192:
                raise ValueError("floor")

        self.watch.check.side_effect = fail
        with self.assertRaisesRegex(ValueError, "floor"):
            candidate.verified_paths(self.watch)
        last = self.watch.record["verification_io"][-1]
        self.assertEqual((last["asset"], last["offset"], last["self_rss_mib"]), ("model", 8192, 1))
        self.assert_closed()
        self.sleep.assert_not_called()

    def test_entry_failure_prevents_open_and_preserves_swap_baseline(self):
        self.watch.record["max_swap_growth_mib"] = 0.01
        with self.assertRaisesRegex(ValueError, "Unstable swap"):
            candidate.verified_paths(self.watch)
        self.plan.assert_not_called()
        self.advice.assert_not_called()

    def test_framed_runner_preserves_wire_proof_and_attempts_on_a_digest_failure(self):
        rows = [synthetic(i, 9, 2, i % 2 == 0) | {"length": 9} for i in range(96)]
        journal = Mock(rows=rows, context_id="fake")
        journal.replay.return_value = framed.PREFIX
        self.assets[-1].path.write_bytes(b"changed")
        with (
            patch.object(framed, "verified_paths", candidate.verified_paths),
            patch.object(framed, "preflight"),
            patch.object(framed, "competing", return_value=False),
            patch.object(framed, "Monitor", return_value=self.watch),
            patch.object(framed, "local_server") as server,
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(ValueError, "SHA256 mismatch for model"),
        ):
            framed.run(Study(self.folder), journal, range(2, 96), float("inf"), Mock(), "fake")
        self.assertEqual(self.watch.record["wire"]["comparisons"], 192)
        self.assertEqual(self.watch.record["stop_index"], 2)
        journal.start.assert_not_called()
        journal.finish.assert_not_called()
        server.assert_not_called()
        self.assert_closed()
