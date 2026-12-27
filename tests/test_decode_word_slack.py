from __future__ import annotations

import sys
import unittest
from array import array
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from decode_word_slack import LIMIT, PERIOD, Queue, audio_id, tick


class ContinuationSlackTests(unittest.TestCase):
    def test_every_tick_rounds_up_to_the_first_available_callback(self):
        for period in (PERIOD, PERIOD // 4):
            for phase in range(PERIOD):
                for at in (0, phase, phase - 1, phase + 1, 6420):
                    result = tick(at, phase, period)
                    self.assertGreaterEqual(result, at)
                    self.assertLess(result - at, period)
                    self.assertEqual((result - phase) % period, 0)

    def test_minimum_delay_is_exact_to_one_sample_across_all_phases(self):
        q = Queue((5700, 8000, 15640), (4000, 5900, 4400), PERIOD // 4, 0, 0)
        for phase in range(PERIOD):
            observed = q.play(phase)
            for extra in (0, 1):
                gaps = []
                for i in (1, 2):
                    late = list(q.requests)
                    late[i] += observed.slack + extra
                    result = replace(q, requests=tuple(late)).play(phase)
                    gaps.extend(result.gaps)
                self.assertEqual(max(gaps) > LIMIT, bool(extra))

    def test_playout_signature_treats_internal_silence_as_audio(self):
        samples = memoryview(array("f", [0.3, 0.2, 0.1, -0.1, -0.2, -0.3]))
        sizes = (2, 4)
        self.assertEqual(audio_id(samples, sizes, (0,)), audio_id(samples, (6,), ()))
        self.assertNotEqual(audio_id(samples, sizes, (1,)), audio_id(samples, sizes, (0,)))
        self.assertNotEqual(audio_id(samples, sizes, (1,)), audio_id(samples, (4, 2), (1,)))
        with self.assertRaises(ValueError):
            audio_id(samples, (2, 5), (0,))

    def test_single_block_has_no_continuation_risk(self):
        q = Queue((7600,), (24000,), PERIOD // 4, 0, 0)
        self.assertIsNone(q.play(16).slack)


if __name__ == "__main__":
    unittest.main()
