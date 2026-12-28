import json
import unittest

from scripts import v6_verb_overlap as check


def scene(n, topic, words):
    return [
        {"id": str(n * 10 + i), "facts": topic, "user": words, "cue": c, "history": h}
        for i, (c, h) in enumerate(
            ((1, "fast yes"), (-1, "fast yes"), (1, "fast no"), (-1, "fast no"))
        )
    ]


class CrossSplitTest(unittest.TestCase):
    def test_counts_independent_domains_once_without_ever_emitting_text(self):
        a = scene(0, "A private marker is near the exit.", "Was it green?")
        b = scene(1, "A concert starts at nine.", "What time does it start?")
        held = scene(2, "The street fair begins at noon.", "What time do the games begin?")
        report = check.counts(a + b, held)
        self.assertEqual(report["reference_worlds"], 2)
        self.assertEqual(report["target_worlds"], 1)
        self.assertEqual(report["history_reused"], 2)
        self.assertEqual(report["fact_token_matches"], 0)
        self.assertEqual(report["user_token_matches"], 0)
        self.assertFalse(report["near_worlds"])
        self.assertNotIn("marker", json.dumps(report))
        self.assertNotIn("fair", json.dumps(report))
        self.assertEqual(report, check.counts(b + a, list(reversed(held))))

    def test_allows_same_template_and_counts_shared_facts_in_a_new_order(self):
        same = scene(1, "Black or blue coat?", "What was ready?")
        new = scene(2, "Blue or black coat.", "What is ready?")
        self.assertEqual(check.counts(same, new)["fact_token_matches"], 1)
        new = scene(
            3,
            "A winter coat was in the locker by the door.",
            "What was ready at the store this morning for that customer?",
        )
        close = scene(
            4,
            "A winter coat was in the locker by the door nearby.",
            "What was ready at the store this morning for that customer now?",
        )
        self.assertEqual(check.counts(new, close)["near_worlds"], 1)
        self.assertLess(check.counts(new, close)["max_similarity"], 1.0)
        self.assertEqual(
            check.counts(scene(5, "Keep it", "Ok"), scene(6, "Coin", "Ok"))["user_token_matches"], 1
        )

    def test_rejects_malformed_held_and_empty_public_inputs(self):
        new = scene(2, "Room four", "What time?")
        for bad in (
            [],
            [dict(new[0], reply="leak")],
            [dict(new[0], facts="*")],
            [dict(new[0], user=7)],
        ):
            with self.assertRaises(ValueError):
                check.counts(new, bad)


if __name__ == "__main__":
    unittest.main()
