from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from decode_word_identity import choose


class IdentityTests(unittest.TestCase):
    def test_duration_match_needs_the_exact_speed_and_full_predicted_text(self):
        prefix = [("Sound", 0.3)]
        lengths = {("Sounds good,", 0.94): 24000}
        decision = choose(prefix, 0.4, 0.94, lengths)
        self.assertTrue(decision.permit("known_long"))
        self.assertFalse(decision.permit("lexical_only"))
        self.assertFalse(choose(prefix, 0.4, 1.0, lengths).permit("known_long"))
        self.assertFalse(choose(prefix, 0.4, 0.94, {("Sounds good.", 0.94): 24000}).permit("known_long"))

    def test_route_is_decided_before_a_later_contradiction(self):
        def stream():
            yield "Got", 0.25
            raise AssertionError("Examined tokens after the decision")

        decision = choose(stream(), 3, 1, {("Got it,", 1): 19000})
        self.assertEqual(decision.at, 0.25)
        self.assertFalse(decision.permit("known_long"))
        self.assertEqual(decision, choose([("Got", 0.25), ("cha", 0.3)], 0.5, 1, {("Got it,", 1): 19000}))

    def test_existing_short_duration_boundary(self):
        for n, approved in ((21599, False), (21600, True)):
            self.assertEqual(choose([("Oh no", 0.4)], 0.6, 1, {("Oh no.", 1): n}).permit("known_long"), approved)

    def test_unsupported_clock_or_nonpublic_prefix_never_uses_fast_path(self):
        for piece, at in (("Oh, that's nice", 1), ("<|content", 0.2), ("", 0.3)):
            self.assertFalse(choose([(piece, at)], 1.3, 1, {}).permit("known_long"))

    def test_non_generic_cannot_be_suppressed_by_a_similar_acknowledgment(self):
        decision = choose([("Oh", 0.2), (", that's", 0.25), (" great", 0.3)], 0.34, 1, {("Oh,", 1): 14800})
        self.assertFalse(decision.generic)
        self.assertTrue(decision.permit("known_long"))
        self.assertTrue(decision.permit("lexical_only"))


if __name__ == "__main__":
    unittest.main()
