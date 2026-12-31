import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts import p115_live_demo as demo


class FakeVoice:
    def __init__(self):
        self.calls = []

    def synthesize(self, text):
        self.calls.append(text)
        return np.full(2400, 0.25, dtype=np.float32)


class TestP115LiveDemo(unittest.TestCase):
    def test_load_wave_16k_resamples_and_trims(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "stereo48.wav"
            t = np.linspace(0, 0.5, 24000, dtype=np.float32)
            stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 440 * t)], axis=1)
            sf.write(p, stereo, 48000)
            wave = demo.load_wave_16k(p)
            self.assertEqual(wave.ndim, 1)
            self.assertEqual(len(wave) % 1280, 0)
            self.assertGreaterEqual(len(wave), 1280)

    def test_split_clause_pieces_avoids_short_mid_phrase_tail(self):
        text = "Got it, want me to leave that call on hold so I can review it?"
        pieces = demo.split_clause_pieces(text, "Got it, want me to leave that call on hold so I can review")
        self.assertEqual(pieces, (text,))
        two_sent = "Hey, take a breath—everything is okay. Want me to check?"
        pieces2 = demo.split_clause_pieces(two_sent, "Hey, take a breath—everything is okay.")
        self.assertEqual(" ".join(pieces2), two_sent)

    def test_synthesize_streaming_overlaps_first_clause(self):
        voice = FakeVoice()

        def fake_decode(on_clause):
            on_clause("Got it, sounds good.")
            return {
                "tokens": [1, 2, 3],
                "text": "Got it, sounds good. I can help with that.",
                "speakable": True,
                "limited": False,
                "first_clause": "Got it, sounds good.",
                "pieces": ["Got it, sounds good.", "I can help with that."],
                "first_token_ms": 10.0,
                "first_clause_ms": 40.0,
                "total_decode_ms": 80.0,
            }

        gen, pcm = demo.synthesize_streaming(voice, fake_decode, first_clause_enabled=True)
        self.assertEqual(voice.calls, ["Got it, sounds good.", "I can help with that."])
        self.assertEqual(len(pcm), 4800)
        self.assertEqual(gen["clipping_samples"], 0)
        self.assertIsNotNone(gen["first_audio_ready_ms"])


if __name__ == "__main__":
    unittest.main()
