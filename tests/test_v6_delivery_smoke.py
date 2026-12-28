import array
import tempfile
import unittest
import wave
from pathlib import Path

from scripts import v6_delivery_smoke as smoke


class OutputCheck(unittest.TestCase):
    def file(self, values, rate=24000):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "audio.wav"
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, rate, 0, "NONE", ""))
            stream.writeframes(array.array("h", values).tobytes())
        return path

    def test_padding_and_exact_signed_values(self):
        a = smoke.audio(self.file([0, 0, -1, 0, 7, 0]))
        b = smoke.audio(self.file([-1, 0, 7]))
        self.assertEqual(a["active_sha"], b["active_sha"])
        self.assertEqual(a["samples"], 3)
        self.assertEqual(a["leading"], 2)
        self.assertEqual(a["trailing"], 1)
        self.assertNotEqual(a["active_sha"], smoke.audio(self.file([-1, 1, 7]))["active_sha"])

    def test_reject_silence_and_wrong_format(self):
        for path in (self.file([]), self.file([0, 0]), self.file([1, 2], 16000)):
            with self.subTest(path=path), self.assertRaises(ValueError):
                smoke.audio(path)

    def test_different_pcm_or_text_fails(self):
        a = {
            "input_sha": "a",
            "samples": 11,
            "ignored": 11,
            "heard": "test",
            "reply": "ok",
            "generated": 1,
            "active_sha": "b",
            "bridge": "c",
        }
        for key in a:
            with self.subTest(field=key), self.assertRaises(ValueError):
                smoke.parity(a, a | {key: None})
        smoke.parity(a | {"onset": 1}, a | {"onset": 2})
