import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from scripts import v6_call as call
from scripts import v6_call_host as host


class Configuration(unittest.TestCase):
    def test_never_opens_a_microphone_implicitly(self):
        for argv in ([], ["--file", "source.wav", "--mic"], ["--mic", "--out", "x"]):
            with (
                self.subTest(argv=argv),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                call.arguments(argv)

    def test_all_four_profiles_preserve_registered_runtime(self):
        record = json.loads(call.RUNTIME.read_bytes())
        for asr in ("stream", "batch"):
            for policy in ("separate", "guarded"):
                args = call.arguments(["--mic", "--asr", asr, "--policy", policy])
                name = ("literal_" if policy == "separate" else "") + asr
                options, streaming = call.options(args, record)
                self.assertEqual(options, record["profiles"][name])
                self.assertIsNot(options, record["profiles"][name])
                self.assertTrue(options["join_unspoken"])
                self.assertTrue(options["event_head"])
                self.assertTrue(options["word_focus"])
                self.assertTrue(options["use_reasoning"])
                self.assertEqual(options["reply_policy"], policy)
                self.assertEqual(options["end_silence_s"], 0.608)
                self.assertFalse(options["speculate"])
                if asr == "stream":
                    self.assertIsNone(options["word_timing"])
                    self.assertFalse(streaming["native_times"])
                    self.assertEqual(
                        streaming["head_path"], Path(record["profiles"]["batch"]["word_timing"])
                    )
                    self.assertEqual(streaming["bundle"], Path(options["affect_encoder"]))
                else:
                    self.assertTrue(options["word_timing"])
                    self.assertFalse(streaming)

    def test_listener_keeps_original_streaming_alignment(self):
        record = json.loads(call.RUNTIME.read_bytes())
        source = record["profiles"]["stream"]["affect_encoder"]
        args = call.arguments(["--mic", "--asr", "stream", "--policy", "guarded", "--listeners"])
        options, streaming = call.options(args, record)
        self.assertNotEqual(Path(source), streaming["bundle"])
        self.assertEqual(streaming["bundle"], call.LISTENERS)
        self.assertEqual(
            options,
            record["profiles"]["stream"]
            | {
                "affect_encoder": str(call.LISTENERS),
                "event_head": str(call.LISTENERS / "event_head.json"),
            },
        )
        self.assertEqual(record["profiles"]["stream"]["affect_encoder"], source)

    def test_replay_never_overwrites_a_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "source.wav"
            path.write_bytes(b"kept")
            existing = call.arguments(["--file", str(path), "--out", str(root)])
            with self.assertRaises(FileExistsError):
                call.log_path(existing)
            new = call.arguments(["--file", str(path), "--out", str(root / "answer")])
            self.assertEqual(call.log_path(new), root / "answer" / "turns.json")
            self.assertEqual(path.read_bytes(), b"kept")
            self.assertIsNone(call.log_path(call.arguments(["--mic"])))

    def test_source_closes_both_streams_on_interrupt(self):
        source = SimpleNamespace(streams=[Mock(), Mock()])
        with self.assertRaises(KeyboardInterrupt), call.open_source(source):
            raise KeyboardInterrupt
        for stream in source.streams:
            stream.close.assert_called_once()

    def test_large_assets_skip_the_file_cache_before_hashing_on_mac(self):
        import fcntl

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.gguf"
            path.write_bytes(b"abc")
            with (
                patch.object(call.sys, "platform", "darwin"),
                patch.object(fcntl, "F_NOCACHE", 48, create=True),
                patch.object(fcntl, "fcntl") as advise,
            ):
                call.verify(
                    {path: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}
                )
                advise.assert_called_once()
                self.assertEqual(advise.call_args.args[1:], (48, 1))

    def test_artifact_integrity_is_checked_independently(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "head"
            path.write_bytes(b"abc")
            files = {str(path): "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}
            call.verify(files)
            path.write_bytes(b"abc4")
            with self.assertRaisesRegex(ValueError, "head"):
                call.verify(files)


class CallHost(unittest.TestCase):
    def test_stale_swap_is_distinct_from_rising_swap(self):
        sample = {
            "swap_mib": 10900,
            "free_pct": 73,
            "pressure": 1,
            "out": 1000,
            "budget": 945,
            "ram": 11920,
            "backing": 8000,
        }
        host.check(sample, sample, True)
        active = sample | {"free_pct": 43, "budget": 687, "ram": 6000, "backing": 5000}
        host.check(sample, active, False)
        for key, value in (
            ("swap_mib", 10910),
            ("pressure", 2),
            ("out", 1001),
            ("budget", 590),
            ("ram", 4600),
            ("free_pct", 30),
        ):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                host.check(sample, active | {key: value}, False)
        for key, value in (("backing", 6100), ("ram", 10600), ("budget", 680)):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                host.check(sample, sample | {key: value}, True)

    def test_reserved_port_and_external_daemons_remain_untouched(self):
        with patch.object(host, "busy", return_value=True), patch.object(host, "subprocess") as sub:
            with self.assertRaisesRegex(RuntimeError, "in use"), host.decoder(False):
                self.fail()
            with host.decoder(True):
                pass
            sub.run.assert_not_called()

    def test_only_own_daemon_stops_even_on_startup_failure(self):
        for failure in (True, False):
            with (
                self.subTest(failure=failure),
                patch.object(host, "busy", return_value=False),
                patch.object(host.subprocess, "run") as run,
                patch.object(host, "OUT", Path(tempfile.gettempdir())),
            ):
                run.side_effect = [RuntimeError("startup") if failure else MagicMock(), MagicMock()]
                with self.assertRaisesRegex(RuntimeError, "startup|session"), host.decoder(False):
                    raise RuntimeError("session")
                start, stop = (c.args[0] for c in run.call_args_list)
                self.assertEqual(start[:2], ["daemon-run", "--name"])
                self.assertEqual(stop, ["daemon-run", "stop", start[2]])
                self.assertNotIn("--replace", start)
                self.assertIn(str(host.PORT), start)
