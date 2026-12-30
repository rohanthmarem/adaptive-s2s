import unittest
from dataclasses import replace

from scripts.policy_sina_cohort import Take, collisions, coverage, panel


REF = {
    "table_1_clips": 10, "speakers": 3, "scripts": 2,
    "utterances_section_2_3": [8, 2],
    "styles": ["a", "b", "c"],
    "CSIF": {"order": ["train", "validation", "test"], "clips": [6, 2, 2], "speakers": [1, 1, 1]},
    "SICV": {"order": [1, 2, 3], "clips": [2, 2, 6], "speakers": [1, 1, 1]},
}


def toy():
    rows = []
    for speaker, sentence, styles, part, fold in (
        ("x", 1, "aabbc", "train", 3), ("x", 2, "c", "train", 3),
        ("y", 1, "bc", "validation", 1), ("z", 1, "a", "test", 2), ("z", 2, "c", "test", 2),
    ):
        for style in styles:
            key = str(len(rows))
            rows.append(Take(key, key + ".wav", speaker, sentence, style, part, fold))
    return rows


class CohortTests(unittest.TestCase):
    def test_cross_products_do_not_drop_repeats_or_require_a_complete_grid(self):
        rows = toy()
        report = panel(rows, REF)
        self.assertEqual(report["issues"], [])
        self.assertEqual(report["empty_design_cells"], 10)
        self.assertEqual(report["extra_distinct_takes"], 2)
        census = report["all"]
        self.assertEqual(census["speakers_with_contrasts"], 2)
        self.assertEqual(census["groups_with_contrasts"], 2)
        self.assertEqual(census["within_style_pairs"], 2)
        self.assertEqual(census["cross_style_pairs"], 9)
        self.assertEqual(census["by_style_pair"], {"a_b": 4, "a_c": 2, "b_c": 3})
        self.assertEqual(census["cells_by_take_count"], {"1": 6, "2": 2})
        self.assertEqual(coverage(rows[::-1]), census)

    def test_split_sizes_alone_do_not_establish_disjointness(self):
        rows = toy()
        rows[0], rows[-1] = replace(rows[0], sicv=2), replace(rows[-1], sicv=3)
        report = panel(rows, REF)
        self.assertNotIn("SICV_record_counts", report["issues"])
        self.assertIn("SICV_speaker_overlap", report["issues"])
        self.assertEqual(report["splits"]["SICV"]["overlapping_speakers"], 2)

    def test_collisions_detect_cross_speaker_and_same_speaker_repeats(self):
        rows = toy()
        for left, right, cross in ((0, 1, 0), (0, 9, 1)):
            hashes = [r.record for r in rows]
            hashes[left] = hashes[right]
            counts = collisions(rows, hashes)
            self.assertEqual(counts, {
                "groups": 1, "records": 2, "across_speaker": cross,
                "across_csif": cross, "across_sicv": cross,
            })
        with self.assertRaises(ValueError):
            collisions(rows, ["a"])
        rows[0] = replace(rows[0], record=rows[-1].record)
        self.assertIn("duplicate_record_or_wave_member", panel(rows, REF)["issues"])

    def test_unknown_identifiers_and_styles_rejected(self):
        rows = toy()
        for change in ({"sicv": True}, {"speaker": ""}, {"sentence": 0}, {"csif": "other"}, {"style": "z"}):
            with self.assertRaises(ValueError):
                panel([replace(rows[0], **change), *rows[1:]], REF)
        self.assertIn("population", panel(rows[1:], REF)["issues"])
