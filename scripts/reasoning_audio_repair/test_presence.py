import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from .common import SOURCE, Rejected, rank
from .presence import last_user, positions, state, summarize, validate


def slots(users, prior):
    return [state(value) for value in list(users) + [None] * (8 - len(users))], [state(value) for value in prior]


class PresenceTest(unittest.TestCase):
    def test_four_distinct_states(self):
        self.assertEqual([state(v) for v in (None, "", " \n\t", "  x ")],
                         ["null", "empty", "whitespace", "nonempty"])
        for bad in (1, ["test"], "abc\x00", "x" * 65537):
            with self.assertRaises(Rejected):
                state(bad)

    def test_nonempty_last_position_uses_trim(self):
        users, _ = slots(["a", " ", "b", "", " \t "], [])
        self.assertEqual(last_user(users), 3)
        self.assertEqual(last_user(["null", "empty", "whitespace"]), 0)

    def test_card_eligible_history_and_separate_missing_flags(self):
        rows = [
            slots(["a", "b", "c"], ["confirmed", "confirmed"]),
            slots(["a", "b", "c"], [None, "confirmed"]),
            slots(["a", "b", "c"], ["confirmed", ""]),
            slots(["a", "b", "c", "d"], ["  ", "", "confirmed"]),
            slots(["a", "b", "c"], ["", None]),
        ]
        stats = summarize(rows)
        with patch.dict(SOURCE, target_rows=5):
            validate(stats)
        self.assertEqual(stats["tasks"]["complete"], 1)
        self.assertEqual(stats["tasks"]["missing_prior"], 4)
        self.assertEqual(stats["tasks"]["all_prior_missing"], 1)
        self.assertEqual(stats["tasks"]["missing_immediate"], 2)
        self.assertEqual(stats["tasks"]["missing_earlier"], 3)
        self.assertEqual(stats["tasks"]["consecutive_missing"], 2)
        self.assertEqual(stats["prior"], {"empty": 3, "null": 2, "whitespace": 1, "nonempty": 5})
        self.assertEqual(stats["user"]["nonempty"], 16)
        self.assertNotIn("confirmed", json.dumps(stats))

    def test_no_user_substitution_or_repair(self):
        result = summarize([slots([], []), slots(["a", "b"], ["x"]), slots(["a", None, "c"], ["x", "y"])])
        self.assertEqual(result["tasks"]["user_outside_range"], 2)
        self.assertEqual(result["tasks"]["user_gap"], 1)
        self.assertEqual(result["tasks"]["complete"], 0)

    def test_all_and_only_eligible_fields_materialized(self):
        user = [f"user_turn_{i}_transcript" for i in range(1, 9)]
        assistant = [f"assistant_turn_{i}_transcript" for i in range(1, 8)]
        summary = {"columns": dict.fromkeys(user + assistant + ["rubric", "user_turn_1_audio.bytes"])}
        materialized = []

        def scalar(name, index):
            def read():
                self.assertIn(index, (0, 2))
                end = 3 if index == 0 else 5
                materialized.append((name, index))
                if name in user:
                    return "spoken" if user.index(name) < end else None
                self.assertLess(assistant.index(name) + 1, end)
                return "reply"

            return SimpleNamespace(as_py=read)

        def stream(archive, group, fields):
            self.assertEqual(group, 0)
            self.assertTrue(fields == user or len(fields) == 1 and fields[0] in assistant[:4])
            for i in range(3):
                yield i, {name: [scalar(name, i)] for name in fields}

        index = [[0, i, rank("toy", i)] for i in (0, 2)]
        with patch("scripts.reasoning_audio_repair.presence.batches", stream):
            result = summarize(positions(None, summary, index))
        self.assertEqual(result["tasks"]["complete"], 2)
        self.assertEqual(len(materialized), 8 * 2 + 2 + 4)
        self.assertEqual(len(set(materialized)), len(materialized))

    def test_incomplete_projection_and_non_aggregate_output(self):
        with self.assertRaisesRegex(Rejected, "invalid_slots"):
            summarize([slots(["a", "b", "c"], ["x"])])
        result = summarize([slots(["a", "b", "c"], ["x", "y"])])
        result["tasks"]["text"] = "not allowed"
        with self.assertRaisesRegex(Rejected, "presence_fields"):
            validate(result)

    def test_reject_mismatched_denominators(self):
        result = summarize([slots(["a", "b", "c"], ["", "y"])])
        with self.assertRaisesRegex(Rejected, "presence_coverage"):
            validate(result)
        result["prior"]["empty"] = 0
        with patch.dict(SOURCE, target_rows=1), self.assertRaisesRegex(Rejected, "presence_coverage"):
            validate(result)


if __name__ == "__main__":
    unittest.main()
