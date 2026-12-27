from __future__ import annotations

import io
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import decode_note_process as process

from adaptive_s2s.types import Transcript, Word


class ProcessASRTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.arange(15, dtype="<f4")[::-1]
        self.result = Transcript("Joël…", [Word("Joël…", 0.12, 0.23, 0.12456234567891)], model="test")

    def test_binary_pipe_larger_than_os_buffer(self):
        chunk = memoryview(bytes(range(256)) * 1024)
        command = [sys.executable, "-B", "-c", "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"]
        self.assertEqual(process.exchange(command, chunk), chunk)

    def test_nonzero_exit_discards_partial_output(self):
        command = [
            sys.executable,
            "-B",
            "-c",
            "import sys; sys.stdin.buffer.read(); print('partial'); sys.exit(2)",
        ]
        with self.assertRaises(subprocess.CalledProcessError) as failure:
            process.exchange(command, memoryview(b"sample"))
        self.assertEqual(failure.exception.returncode, 2)

    def test_short_path_never_spawns_or_reloads(self):
        recognizer = process.ProcessNoteASR("test")
        cached = recognizer._model = object()
        with (
            patch.object(process, "exchange") as launch,
            patch.object(process.NoteASR, "transcribe", return_value=self.result),
        ):
            self.assertIs(recognizer.transcribe(self.audio), self.result)
            self.assertIs(recognizer._model, cached)
            launch.assert_not_called()

    def test_exact_cutoff_sends_float32_pcm_and_receives_complete_result(self):
        def run(cmd, input):
            self.assertIsInstance(input, memoryview)
            self.assertEqual(cmd[3:], ["test", "int8", "15"])
            buffer = io.StringIO()
            with (
                patch.object(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(input))),
                patch.object(sys, "stdout", buffer),
                patch.object(process.NoteASR, "transcribe", return_value=self.result) as recognize,
            ):
                process.recognize(cmd[3], cmd[4], int(cmd[5]))
                self.assertEqual(recognize.call_args.args[0].tobytes(), self.audio.tobytes())
            return buffer.getvalue().encode("ascii")

        recognizer = process.ProcessNoteASR("test")
        recognizer._model = object()
        with patch.object(process, "MIN_SAMPLES", 15), patch.object(process, "exchange", run):
            self.assertEqual(recognizer.transcribe(self.audio.astype("float64")), self.result)
            self.assertIsNone(recognizer._model)

    def test_non_cpu_and_multichannel_inputs_rejected(self):
        with self.assertRaisesRegex(ValueError, "CPU"):
            process.ProcessNoteASR(device="mps").transcribe(self.audio)
        with self.assertRaisesRegex(ValueError, "mono"):
            process.ProcessNoteASR().transcribe(self.audio[:, None])

    def test_malformed_input_fails_before_model_load(self):
        for data in [b"", b"xxx", b"xxxxx"]:
            with (
                patch.object(process, "MIN_SAMPLES", 1),
                patch.object(process, "NoteASR") as recognizer,
                patch.object(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(data))),
                self.assertRaisesRegex(ValueError, "PCM length"),
            ):
                process.recognize("test", "int8", 1)
            recognizer.assert_not_called()

    def test_failed_child_no_retry_in_caller(self):
        with (
            patch.object(process, "MIN_SAMPLES", 1),
            patch.object(process, "exchange", side_effect=subprocess.CalledProcessError(9, "asr")),
            patch.object(process.NoteASR, "transcribe") as local,
            self.assertRaises(subprocess.CalledProcessError),
        ):
            process.ProcessNoteASR().transcribe(self.audio)
        local.assert_not_called()


if __name__ == "__main__":
    unittest.main()
