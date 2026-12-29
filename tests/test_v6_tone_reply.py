import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from scripts import v6_tone_reply as app


class Precision(unittest.TestCase):
    def test_new_process_requests_full_fp32(self):
        env = {}
        app.precision(env, {})
        self.assertEqual(env["MLX_ENABLE_TF32"], "0")
        app.precision(env, {"mlx.core": object()})

    def test_refuse_conflicting_or_late_settings(self):
        for env, modules in (({}, {"mlx.core": object()}), ({"MLX_ENABLE_TF32": "1"}, {})):
            initial = env.copy()
            with self.assertRaises(RuntimeError):
                app.precision(env, modules)
            self.assertEqual(env, initial)


class Options(unittest.TestCase):
    def test_requires_positive_recording_consent(self):
        with redirect_stderr(io.StringIO()):
            for flags in (
                [],
                ["--mic", "--out", "dir"],
                ["--mic", "--file", "in"],
                ["--mic", "--mode", "early"],
                ["--mic", "--audit"],
                ["--mic", "--control", "text", "--replay"],
                ["--file", "in"],
            ):
                with self.subTest(flags=flags), self.assertRaises(SystemExit):
                    app.options(flags)

    def test_opt_in_controls(self):
        flags = app.options(["--mic"])
        self.assertEqual(
            (flags.mode, flags.control, flags.encoder, flags.asr),
            ("call", "audio", "gated", "stream"),
        )
        self.assertFalse(flags.audit)
        flags = app.options(
            ["--file", "in", "--out", "dir", "--mode", "delayed", "--audit", "--encoder", "late"]
        )
        self.assertEqual(flags.out, Path("dir"))
        self.assertTrue(flags.audit)

    def test_streamed_audio_goes_once_in_order(self):
        pcm = np.linspace(-0.03, 0.03, 16012, dtype=np.float32)
        receiver = Mock()
        receiver.finish.return_value = SimpleNamespace(
            status="ok", speech=SimpleNamespace(text="Please help")
        )
        clock = Mock()
        clock.begin.return_value = receiver
        turn, timings = app.recognize(clock, pcm)
        self.assertEqual(turn.text, "Please help")
        self.assertIsNone(turn.previous)
        self.assertEqual(timings["blocks"], 13)
        self.assertEqual(receiver.push.call_count, 13)
        np.testing.assert_array_equal(
            pcm, np.concatenate([c.args[0] for c in receiver.push.call_args_list])
        )
        self.assertFalse(turn.samples.flags.writeable)
        self.assertGreaterEqual(timings["max_push_s"], 0)
        receiver.finish.assert_called_once()
        receiver.cancel.assert_not_called()

    def test_abstain_on_recognition_failure(self):
        clock = Mock()
        receiver = clock.begin.return_value
        receiver.finish.return_value = SimpleNamespace(status="declined", speech=None)
        with self.assertRaises(ValueError):
            app.recognize(clock, np.ones(1280, np.float32))
        receiver.push.side_effect = RuntimeError("unavailable")
        with self.assertRaises(RuntimeError):
            app.recognize(clock, np.ones(1280, np.float32))
        receiver.cancel.assert_called()

    def test_readout_rejects_drift(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "context.pt"
            path.write_bytes(b"abc")
            self.assertEqual(
                app.verified(
                    path, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
                ),
                b"abc",
            )
            with self.assertRaises(ValueError):
                app.verified(path, "a" * 64)
            link = path.with_name("pointer")
            link.symlink_to(path)
            with self.assertRaises(ValueError):
                app.verified(
                    link, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
                )

    def test_receipt_is_exclusive_and_finite(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "receipt.json"
            app.save(path, {"value": 1.25})
            with self.assertRaises(FileExistsError):
                app.save(path, {"value": 7})
            self.assertEqual(json.loads(path.read_bytes()), {"value": 1.25})
            bad = path.with_name("bad")
            with self.assertRaises(ValueError):
                app.save(bad, {"value": float("nan")})
            self.assertFalse(bad.exists())
