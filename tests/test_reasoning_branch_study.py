import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import benchmark_reasoning_branch as bench
import reasoning_branch_clocks as clocks
import reasoning_branch_tokens as tokenizer


class TokenFixtureTests(unittest.TestCase):
    def test_metadata_is_bounded_even_on_a_bad_file(self):
        source = Mock()
        source.read.return_value = b"not a GGUF header"
        with self.assertRaisesRegex(ValueError, "metadata header"):
            tokenizer.read_vocabulary(source)
        source.read.assert_called_once_with(11979968)

    def test_lowest_rank_then_leftmost_merge(self):
        ranks = {b"a": 0, b"b": 1, b"c": 2, b"bc": 3, b"ab": 4, b"aa": 5}
        self.assertEqual(tokenizer.combine(b"abc", ranks), [0, 3])
        self.assertEqual(tokenizer.combine(b"aaa", ranks), [5, 0])
        self.assertEqual(tokenizer.combine(b"abcc", ranks), [0, 3, 2])
        self.assertEqual(tokenizer.combine(b"ab", ranks), [4])
        with self.assertRaisesRegex(ValueError, "length"):
            tokenizer.combine(b"a" * 513, ranks)

    def test_unicode_digits_and_whitespace_round_trip_as_pretokens(self):
        for phrase in ("café, it's 1:05!", "今晚 4999", " 🙂  —  🤷🏽", "one\r\ntwo  ", "e\u0301\tß"):
            self.assertEqual("".join(tokenizer.WORDS.findall(phrase)), phrase)
        self.assertEqual(tokenizer.WORDS.findall("1234567"), ["123", "456", "7"])


def event(ordinal, speaker):
    return bench.Event(str(ordinal), speaker, ordinal * 2, ordinal * 2 + 1, f"turn {ordinal}")


class CausalTimingTests(unittest.TestCase):
    def setUp(self):
        self.events = [event(i, speaker) for i, speaker in enumerate("ababa")]

    def test_only_history_changes_the_prefix(self):
        expected = bench.preceding(self.events, 2)
        alternate = [*self.events[:3], event(3, "third")]
        self.assertEqual(bench.preceding(alternate, 2), expected)
        self.assertEqual(bench.preceding(self.events[:3], 2), expected)
        self.assertEqual(
            [(t.role, t.text) for t in expected[0]], [("user", "turn 0"), ("assistant", "turn 1")]
        )
        self.assertEqual(expected[1], "b")
        self.assertEqual(bench.following(self.events, 2, expected[1]), ("turn 3", 2000))
        self.assertEqual(bench.following(alternate, 2, expected[1]), (None, None))

    def test_no_jump_past_overlap_empty_or_same_side(self):
        for edited in (
            replace(self.events[3], start=4.75),
            replace(self.events[3], text=""),
            replace(self.events[3], speaker="a"),
            replace(self.events[3], speaker=None),
        ):
            with self.subTest(edited=edited):
                alternative = [*self.events[:3], edited, self.events[4]]
                self.assertEqual(bench.following(alternative, 2, "b"), (None, None))

    def test_no_invented_arrival_after_last_response(self):
        self.assertEqual(bench.following(self.events[:-1], 2, "b"), ("turn 3", None))
        self.assertEqual(bench.following(self.events, 4, "b"), (None, None))

    def test_no_lookback_beyond_a_dyad_or_limit(self):
        events = [event(i, s) for i, s in enumerate("ab" * 10)]
        self.assertEqual(len(bench.preceding(events, 19)[0]), 8)
        events[15] = replace(events[15], speaker="x")
        self.assertEqual(len(bench.preceding(events, 19)[0]), 3)

    def test_validate_timing_source(self):
        with self.assertRaises(ValueError):
            bench.Event.load({"split": "train"})

    def test_idle_time_can_hide_all_of_the_recovery(self):
        self.assertEqual(clocks.exposed(3100, 2100, 0), 1000)
        self.assertEqual(clocks.exposed(3100, 2100, 2800), 300)
        self.assertEqual(clocks.exposed(3100, 2100, 4000), 0)
        self.assertEqual(clocks.exposed(90, 200, 150), -50)
        with self.assertRaises(ValueError):
            clocks.exposed(90, 200, -1)

    def test_logged_times_bound_each_task(self):
        log = "1.02.003.004 I slot op: id 0 | task 7 | new prompt, tail\n"
        self.assertEqual(bench.server_event(log, 7, "new prompt"), 62003004)
        self.assertIsNone(bench.server_event(log, 8, "new prompt"))
        with self.assertRaises(ValueError):
            bench.server_event(log * 2, 7, "new prompt")

    def test_clocks_treat_rounds_as_repeats(self):
        panels = []
        for name, latency in (("a", 3.1), ("a", 3.3), ("b", 2.2)):
            row = {
                "suite": "policy",
                "id": name,
                "prompt_sha256": "a",
                "reply_sha256": "b",
                "prime_s": 0.5,
                "prime_to_phrase_s": 1.5,
                "first_phrase_s": 1,
                "total_s": 2,
                "next_prime_s": latency,
            }
            panels.append((row, row | {"next_prime_s": 2}))
        result = clocks.clock_summary(panels, [0])
        self.assertEqual(result["cases"], 2)
        self.assertEqual(result["pairs"], 3)
        self.assertEqual(result["append_minus_checkpoint_next_prime_ms"]["mean"], 700)
        with self.assertRaises(ValueError):
            clocks.clock_summary([(row, row | {"reply_sha256": "changed"})], [0])

    def test_recorded_first_turn_priming_and_policy_reset(self):
        result = clocks.recorded()
        self.assertEqual(result["raw"]["append_next_extends"], 10)
        self.assertEqual(result["policy"]["append_next_extends"], 0)
        self.assertEqual(result["policy"]["current_prompt_pairs"], 6)
        self.assertEqual(result["policy"]["exact_only"]["cases"], 2)

    def test_rehearsal_never_relies_on_token_count_alone(self):
        self.assertEqual(bench.common((3, 4, 2), (3, 5, 2)), 1)
        self.assertEqual(bench.common((1, 2), (1, 2, 3)), 2)
        self.assertEqual(bench.common((1, 3), ()), 0)
        self.assertEqual(bench.footprint(320), bench.SNAPSHOT_LIMIT)
        self.assertGreater(bench.footprint(321), bench.SNAPSHOT_LIMIT)


if __name__ == "__main__":
    unittest.main()
