import unittest

from scripts.utterance_boundary.deadline import CapDeadline
from scripts.utterance_boundary.development import cases
from scripts.utterance_boundary.replay import CHUNKS, Schedule, chunks, observe
from scripts.utterance_boundary.soft import SoftGuard


class TestCapDeadline(unittest.TestCase):
    def test_later_clause_cannot_restart_the_original_word_limit(self):
        text = '“One two three four five six seven, eight '
        self.assertFalse(SoftGuard(first_max_words=4).feed(text))
        for mode in CHUNKS:
            stream = CapDeadline(first_max_words=4)
            trial = [phrase for piece in chunks(text, mode) for phrase in stream.feed(piece)]
            self.assertTrue(trial)
            self.assertEqual(" ".join(trial + stream.flush()), '"One two three four five six seven, eight')

    def test_every_clause_placement_through_the_deadline(self):
        for cap in range(1, 9):
            for floor in (1, 2, 4):
                for opening in ('"', '(', '[', '«'):
                    for location in range(1, cap + 5):
                        for mark in (",", ":", ";", "—"):
                            words = [opening + "one"] + ["two"] * (cap + 3)
                            words[location - 1] += mark
                            stream = CapDeadline(first_max_words=cap, first_min_words=floor)
                            committed = [p for word in words for p in stream.feed(word + " ")]
                            self.assertTrue(committed)
                            self.assertEqual(" ".join(committed + stream.flush()), " ".join(words))

    def test_unlimited_mode_matches_the_frozen_soft_guard(self):
        for case in cases():
            schedule = Schedule.steps(chunks(case.text, "pieces"))
            self.assertEqual(observe(SoftGuard, case, schedule), observe(CapDeadline, case, schedule))

    def test_known_counterexample_changes_time_without_promising_a_safe_quote(self):
        case = next(c for c in cases() if c.key == "tradeoffs.11")
        schedule = Schedule.steps(chunks(case.text, "pieces"))
        a, b = [observe(factory, case, schedule, 4) for factory in (SoftGuard, CapDeadline)]
        self.assertTrue(a.cap_delay)
        self.assertFalse(b.cap_delay)
        self.assertLess(b.first, a.first)
        self.assertEqual(a.legacy.unsafe, b.legacy.unsafe)
        self.assertTrue(b.legacy.unsafe)
        self.assertFalse(b.violations)
