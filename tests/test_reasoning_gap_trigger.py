import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_gap_data import ACTIONS
from reasoning_gap_trigger import Candidate, stream, track


class TriggerTests(unittest.TestCase):
    def test_voice_thresholds_and_carry(self):
        p = [0.35, 0.5, 0.35, 0.35, 0.35, 0.34, 0.49] + [0] * 5
        events, limits, active = track(p)
        self.assertEqual(tuple(active), (0, 1, 1, 1, 1) + (0,) * 7)
        self.assertEqual(events, (Candidate(1, 5, 4, 1),))
        self.assertEqual(limits, (7,))
        self.assertEqual(events[0].tick, 2)
        self.assertEqual(list(stream(p, lambda c: 7)), [12])

    def test_rearm_for_each_gap_independent_of_last_decision(self):
        p = [1] * 4 + [0] * 8 + [1] * 4 + [0] * 100
        self.assertEqual(list(stream(p, lambda c: 7)), [11, 23])
        self.assertEqual(list(stream(p, lambda c: 11)), [27])
        self.assertEqual(list(stream(p, lambda c: 94)), [110])
        self.assertEqual(track(p)[1], (8, 100))

    def test_no_end_padding_and_minimum_mass(self):
        self.assertFalse(track([1] * 3 + [0] * 100)[0])
        self.assertFalse(track([1] * 4 + [0] * 6)[0])
        self.assertFalse(track([0] * 60)[0])
        self.assertFalse(list(stream([1] * 4 + [0] * 10, lambda c: 11)))
        p = [1] * 2 + [0] * 6 + [1] * 2 + [0] * 7
        self.assertEqual(track(p)[0], (Candidate(0, 10, 4, 0),))

    def test_cancel_through_deadline_and_reject_unqualified_run(self):
        p = [1] * 4 + [0] * 10 + [1] + [0] * 20
        self.assertFalse(list(stream(p, lambda c: 11)))
        self.assertEqual(list(stream(p, lambda c: 7)), [11])
        self.assertEqual(len(track(p)[0]), 1)

    def test_no_current_or_future_signal_needed(self):
        prefix = [1] * 9 + [0] * 7
        original = track(prefix)[0]
        for extra in ([0] * 80, [1] * 80, [0, 0, 1, 0] * 10):
            self.assertEqual(track(prefix + extra)[0][:1], original)
            seen = []
            list(
                stream(prefix + extra, lambda c, records=seen: records.append(c) or 19)
            )
            self.assertEqual(seen[0], original[0])
        for n in range(4, 80):
            event = track([1] * n + [0] * 7)[0][0]
            self.assertLessEqual(event.tick * 80, n * 32)
            self.assertGreater((event.tick + 1) * 80, n * 32)

    def test_equivalent_wall_clock_for_all_waits(self):
        rng = random.Random(52)
        p = []
        for _ in range(150):
            p.extend([rng.choice([0.3, 0.35, 0.5, 0.7])] * rng.randint(1, 21))
            p.extend([0] * rng.randint(0, 95))
        events, limits, _ = track(p)
        for d in ACTIONS:
            expected = [e.stop + d for e, cap in zip(events, limits) if d <= cap]
            self.assertEqual(expected, list(stream(p, lambda c, wait=d: wait)))

    def test_reject_invalid_controls_and_values(self):
        for bad in (float("nan"), -0.2, 1.00001):
            with self.assertRaises(ValueError):
                track([0, 1, bad])
        with self.assertRaises(ValueError):
            list(stream([1] * 4 + [0] * 7, lambda c: 5))
