import unittest
from collections import Counter
from random import Random

from scripts.maptask_context import (
    QUIET,
    TICK,
    WINDOW,
    audit,
    channel,
    locate,
    observed,
    rows,
    swapped,
)
from scripts.maptask_source import name


class ContextPrefix(unittest.TestCase):
    def test_endpoint_requires_observed_gap_and_never_uses_unfinished_word(self):
        onset = 100 * TICK
        units = [
            (onset - 6 * TICK, onset - 3 * TICK, ("old",)),
            (onset - 400, onset + 100, ("unfinished",)),
            (onset, onset + 200, ("target",)),
        ]
        values = audit(units, onset)
        self.assertEqual(values["text"], "old")
        self.assertEqual(values["gap"], 0)
        self.assertEqual(values["silence"], 3)
        self.assertNotIn("unfinished", str(observed(units, onset)))
        exact = [(onset - 8 * TICK, onset - QUIET, ("one",))]
        self.assertEqual(audit(exact, onset)["text"], "one")
        self.assertEqual(channel([(exact[0][0], onset - QUIET + 1, ("one",))], onset)["text"], "")

    def test_old_tokens_removed_and_overlap_occupancy_not_double_counted(self):
        onset = 2 * WINDOW
        units = [
            (0, WINDOW // 2, ("early",)),
            (WINDOW - 1, WINDOW + 500, ("partial",)),
            (onset - TICK, onset - 1, ("recent",)),
            (onset - 200, onset + TICK, ("noise",)),
        ]
        values = audit(units, onset)
        self.assertEqual(values["text"], "")
        self.assertEqual(values["occupancy"][0], 8)
        self.assertEqual(channel([], 0)["gap"], WINDOW // TICK)
        text = tuple(str(k) for k in range(12))
        self.assertEqual(audit([(300, 800, text)], 12000)["text"], "4 5 6 7 8 9 10 11")

    def test_independent_start_without_move_labels(self):
        units = [(1200, 3500, ("here",)), (4200, 5700, ("there",))]
        r = {
            "text": "here there",
            "dialogue": "q2nc4",
            "role": "g",
            "id": name("q2nc4/g/1200/5700"),
            "frames": 4500,
        }
        self.assertEqual(locate(r, units), 1200)
        with self.assertRaises(ValueError):
            locate({**r, "frames": 4271}, units)
        with self.assertRaises(ValueError):
            rows("test")

    def test_donors_are_a_maximal_cross_dialogue_permutation(self):
        rng = Random(66)
        for _ in range(30):
            data = [
                {"id": str(i), "dialogue": rng.choice("aaabc"), "role": "g", "text": "x"} for i in range(40)
            ]
            order = swapped(data, True)
            self.assertEqual(sorted(order), list(range(len(data))))
            n = max(Counter(r["dialogue"] for r in data).values())
            self.assertEqual(sum(i == j for i, j in enumerate(order)), max(0, 2 * n - len(data)))
            for i, j in enumerate(order):
                if i != j:
                    self.assertNotEqual(data[i]["dialogue"], data[j]["dialogue"])
            data[0]["text"] = "unique"
            data[1]["role"] = "f"
            self.assertEqual(swapped(data, True)[:2], [0, 1])
