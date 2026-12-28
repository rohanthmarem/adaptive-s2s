import unittest

from scripts import v6_delivery_pool_smoke as smoke


class TestVoicePair(unittest.TestCase):
    def pair(self):
        old = {
            "input_sha": "x",
            "samples": 641,
            "ignored": 18,
            "heard": "test",
            "reply": "what",
            "generated": 17,
            "active_sha": "a",
            "bridge": "f",
            "start_sample": 512,
            "received": 35451,
            "readout": "x",
            "stream_seconds": 0.14,
            "origin": "stream",
        }
        new = old | {"stream_seconds": 0.01, "origin": "replay"}
        return old, new

    def test_equal_wave_and_transcript_allow_real_clock_differences(self):
        a, b = self.pair()
        self.assertEqual(smoke.pair(a, b), {"stream": a, "replay": b})

    def test_swapped_or_omitted_replay_cannot_pass(self):
        a, b = self.pair()
        with self.assertRaises(ValueError):
            smoke.pair(b, a)
        with self.assertRaises(ValueError):
            smoke.pair(a, a)
        for k, v in a.items():
            if k in {"origin", "stream_seconds"}:
                continue
            with self.subTest(k=k), self.assertRaises(ValueError):
                smoke.pair(a, b | {k: str(v) + "-other"})
