from __future__ import annotations

import contextlib
import inspect
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from inkling_duplex import live


class TestOptIn(unittest.TestCase):
    def options(self, *args):
        with (
            patch.object(sys, "argv", ["live", *args]),
            patch.object(live, "converse", return_value={"latency": {}}) as call,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            live.main()
            return call.call_args

    def test_default_and_explicit_off_preserve_call(self):
        for flags in ([], ["--no-wake-on-audio"]):
            args, options = self.options(*flags)
            self.assertIsInstance(args[0], live.MicSource)
            self.assertEqual(options, {})
        parameter = inspect.signature(live.converse).parameters["audio_handoff"]
        self.assertIs(parameter.default, None)
        self.assertIs(parameter.kind, inspect.Parameter.KEYWORD_ONLY)

    def test_only_explicit_microphone_can_attach(self):
        args, options = self.options("--wake-on-audio", "--preview-speech")
        self.assertTrue(args[1].preview_speech)
        self.assertIs(options["audio_handoff"], live.wake_on_audio)
        frames = args[0].frames
        port = options["audio_handoff"](args[0])
        self.assertIsNot(frames, args[0].frames)
        self.assertIs(port.frames, args[0].frames)
        self.assertAlmostEqual(live.FRAME_S, 0.032)

    def test_incompatible_file_source_rejected_before_open(self):
        with patch.object(live, "FileSource") as source, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                self.options("--wake-on-audio", "--file", "none.wav")
            self.assertEqual(exc.exception.code, 2)
            source.assert_not_called()


if __name__ == "__main__":
    unittest.main()
