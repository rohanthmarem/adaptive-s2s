import unittest
from dataclasses import replace

from scripts import v6_prosem as ps
from scripts import v6_translate_corpus as cut


def fixture():
    return [
        ps.Example(i, "P", txt, i % 3, translation)
        for i, (txt, translation) in enumerate([
            ("어디 가요", "Where are you going?"),
            ("어디 가요", "Are you going anywhere?"),
            ("어디 가요", "Are you going anywhere?"),
            ("누가 왔어", "Did somebody come?"),
            ("누가 왔어", "Who came?"),
        ])
    ]


class TranslationTables(unittest.TestCase):
    def test_options_hide_assignment_and_keep_equal_references(self):
        rows = fixture()
        candidates = cut.options(rows)
        self.assertEqual(candidates[0], candidates[1])
        self.assertEqual(candidates[0].count(rows[1].english), 2)
        swapped = [
            replace(row, english=rows[(k + 1) % 3].english) if k < 3 else row
            for k, row in enumerate(rows)
        ]
        self.assertEqual(cut.options(swapped), candidates)
        self.assertNotEqual(cut.assignment(rows), cut.assignment(swapped))
        self.assertEqual(sorted(cut.assignment(rows)[:3]), [0, 1, 2])
        self.assertEqual([cs[i] for cs, i in zip(candidates, cut.assignment(rows))],
                         [r.english for r in rows])

    def test_blank_targets_and_singleton_prompts_are_errors(self):
        rows = fixture()
        with self.assertRaises(ValueError):
            cut.options(rows[:-1])
        with self.assertRaises(ValueError):
            cut.options([replace(rows[0], english=""), *rows[1:]])

    def test_source_assignment_uses_raw_sheet_three_english_without_extra_spaces(self):
        info = [{"A": "가다", "C": "어디 가요", "D": "wh", "E": " Where to? "}]
        spoken = [{"A": "0", "B": "어디 가요", "C": "wh", "D": " Where to? "}]
        self.assertEqual(ps.read_rows(info, spoken)[0].english, "Where to?")

    def test_pair_count_and_zero_test_exposure_in_design(self):
        data = cut.PLAN["data"]
        self.assertEqual(cut.PLAN["parent"], ps.digest(ps.PLAN))
        self.assertEqual(data["held_rows"], 2552)
        self.assertEqual(data["held_pairs"], 2528)
        self.assertFalse(cut.PLAN["default"])
        with self.assertRaises(ValueError):
            cut.receipt("guess")
