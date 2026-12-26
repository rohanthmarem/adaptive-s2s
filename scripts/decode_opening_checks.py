from __future__ import annotations

import json
import unittest
from collections import Counter
from dataclasses import replace
from itertools import product

from decode_opening_clock import readback, shift, speculate, time_blocks
from decode_opening_data import load
from decode_opening_draft import Verification, proposals, remap_blocks, verify_clock, verify_greedy, verify_trace
from decode_opening_policy import Guess, has_verified_readback, heads, readback_slot


def check_rollback():
    counts = Counter()
    for length, trigger, depth, eos in product((2, 117, 256, 1000), (1, 2), range(1, 5), (False, True)):
        for accepted in range(depth + 1):
            prefix = (79, 80)[:trigger]
            draft = (72, 72, 12, 13)[:depth]
            bonus = 200010 if eos else 55
            logits = (*draft[:accepted], bonus, *([91] * (depth - accepted)))
            state = list(range(length)) + list(prefix) + list(draft)
            removals = []

            def remove(first, last, removals=removals, state=state, depth=depth):
                removals.append((first, last))
                if last != -1 or first <= 0 or first > len(state) or len(state) - first > depth:
                    return False
                del state[first:]
                return True

            output = verify_greedy(
                length, prefix, draft, logits, slots=depth, remove=remove, position=lambda state=state: len(state) - 1
            )
            expected = (*prefix, *draft[:accepted], bonus)
            if output != expected or tuple(state[length:]) != expected[:-1]:
                raise ValueError("Synthetic target continuation or state drifted")
            if len(removals) != int(accepted < depth):
                raise ValueError("Missing or repeated rollback")
            if not eos:
                state.append(bonus)
                if tuple(state[length:]) != output:
                    raise ValueError("Next decoding position changed")
            counts[depth - accepted] += 1
    return dict(sorted(counts.items()))


class DraftTests(unittest.TestCase):
    def test_all_rollback_depths_and_stop(self):
        self.assertEqual(check_rollback(), {0: 64, 1: 64, 2: 48, 3: 32, 4: 16})

    def test_fail_closed(self):
        args = {
            "prompt_length": 12,
            "confirmed": (7,),
            "proposed": (8, 9),
            "predictions": (10, 11, 12),
            "slots": 2,
            "remove": lambda *_: True,
            "position": lambda: 14,
        }
        for change in (
            {},
            {"position": lambda: 12},
            {"remove": lambda *_: False},
            {"slots": 1},
            {"predictions": (9, 10)},
            {"predictions": (200008, 9, 10)},
            {"predictions": (8, 200006, 10)},
            {"proposed": (200001, 9)},
            {"confirmed": (200004,)},
            {"proposed": ()},
        ):
            with self.assertRaises(ValueError):
                verify_greedy(**{**args, **change})

    def test_verified_clock_includes_the_first_error_and_one_bonus(self):
        v = Verification(1, 4, 2, 0.41, 0.51)
        self.assertEqual(v.rollback, 2)
        self.assertEqual(v.remap(0.35, 0.04, 0.01), 0.35)
        for at in (0.41, 0.46, 0.51):
            self.assertAlmostEqual(v.remap(at, 0.04, 0.01), 0.46)
        self.assertAlmostEqual(v.remap(0.56, 0.04, 0.01), 0.51)
        self.assertAlmostEqual(replace(v, accepted=0, bonus=0.41).remap(0.56, 0.04, 0.01), 0.61)

    def test_greedy_mismatch_discards_remaining_draft(self):
        pos = [13]

        def remove(first, last):
            self.assertEqual((first, last), (12, -1))
            pos[0] = first - 1
            return True

        actual = verify_greedy(10, (3,), (4, 5, 6), (4, 8, 6, 77), slots=3, remove=remove, position=lambda: pos[0])
        self.assertEqual(actual, (3, 4, 8))


class EligibilityTests(unittest.TestCase):
    def test_readback_rejects_sensitive_or_ambiguous_delivery(self):
        text = "Monday at two works"
        cue = json.dumps(text) + " w1-w4 terminal=fall tone=neutral evidence=good"
        self.assertEqual(readback_slot(text, cue), "monday at two")
        for tag in ("appeal=high", "uncertain=likely", "hesitation=high", "length=long", "valence=neg"):
            self.assertIsNone(readback_slot(text, cue + " " + tag))
        for c in ("", cue.replace("good", "noisy"), cue.replace("neutral", "sad"), cue.replace("fall", "rise")):
            self.assertIsNone(readback_slot(text, c))
        for t in ("Maybe Friday works", "Don't book Tuesday", "Say Friday works", "Yes, set Friday?", "I feel awful."):
            self.assertIsNone(readback_slot(t, json.dumps(t) + " terminal=fall tone=neutral evidence=good"))

    def test_unconfirmed_or_changed_value_keeps_acknowledgement(self):
        text = "Yes, definitely set Monday at two."
        cue = json.dumps(text) + " w1-w6 terminal=rise evidence=good"
        opener = "Got it,"
        for token, time, change in (
            ("Monday at two.", 0.5, True),
            ("Monday at two.", 0.501, False),
            ("Monday at three.", 0.4, False),
            ("Monday at two?", 0.4, False),
            ("Monday at two for the review.", 0.4, False),
            ("we'll plan on Monday at two.", 0.4, False),
        ):
            accepted, at = has_verified_readback(text, cue, opener, [(0.2, opener), (time, token)], [], 0.5)
            self.assertEqual(accepted, change)
            self.assertLessEqual(at, 0.5)
        self.assertEqual(has_verified_readback(text, cue, "Oh nice,", [], [], 0.6), (False, None))
        self.assertEqual(
            has_verified_readback(text, cue, opener, [], [("Got it,", 0.1), (" we", 0.2)], 0.5), (False, 0.2)
        )


class TimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load("development")

    def test_identity_matches_observer(self):
        for t in self.rows:
            blocks = remap_blocks(t, lambda when: when)
            for a, b in zip(t.blocks, blocks, strict=True):
                self.assertAlmostEqual(a.time, b.time)
            self.assertEqual(time_blocks(blocks), time_blocks(t.blocks))
            self.assertEqual(shift(t, t.preserved)["phrase"], 0)

    def test_no_rejected_speech_can_be_played(self):
        for t in self.rows:
            change = speculate(t, Guess("Wrong phrase.", 0, 1), 0.75)
            self.assertEqual(change.match, 0)
            self.assertEqual(change.omitted, 0)
            self.assertLessEqual(shift(t, change)["phrase"], 0)
            for old, new in zip(t.blocks, change.blocks, strict=True):
                self.assertGreaterEqual(new.time, old.time)
                self.assertEqual(old.samples, new.samples)

    def test_lookup_uses_only_the_prefix(self):
        table = proposals(self.rows)
        self.assertEqual(table, {("Got",): (" it", ","), ("Oh",): (",", " that", "'", "s")})
        guesses = heads((r.group, r.tokens["pieces"], r.head["text"]) for r in self.rows)
        for t in self.rows:
            v = verify_trace(t, table)
            if not v:
                continue
            hypothesis = t.dispatch(guesses)
            if hypothesis:
                self.assertLess(hypothesis.at, t.head["preview_s"])
            missed = verify_trace(t, table, forced_failure=True)
            self.assertEqual(missed.accepted, 0)
            self.assertEqual(missed.suggested, v.suggested)
            for cost in (0, 40, 180):
                paid = verify_clock(t, missed, cost, 10)
                self.assertLessEqual(shift(t, paid)["phrase"], 0)
                self.assertGreaterEqual(shift(t, verify_clock(t, v, cost, 10))["phrase"], shift(t, paid)["phrase"])

    def test_readback_preserves_the_content_clock(self):
        for t in self.rows:
            output = readback(t)
            if output.omitted:
                self.assertEqual(t.head["text"], "Got it,")
                self.assertEqual(output.blocks, t.blocks[1:])
                self.assertEqual(t.index, 1)
                self.assertLessEqual(shift(t, output)["onset"], 0)


if __name__ == "__main__":
    unittest.main()
