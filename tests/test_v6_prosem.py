import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import v6_prosem as ps


class ProsemIdentityTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            ps.Example(0, "지도하다", "누가 알려 줘요", 1),
            ps.Example(1, "지도하다", "누가 알려 줘요", 2),
            ps.Example(2, "가다", "누가 가요", 0),
            ps.Example(3, "가다", "누가 가요", 1),
            ps.Example(4, "가다", "누가 가요", 2),
        ]

    def test_pairs_do_not_use_recording_order(self):
        summary = ps.inventory(self.records[::-1])
        self.assertEqual(summary, ps.inventory(self.records))
        self.assertEqual(summary["pairs"], 4)
        self.assertEqual(summary["wh_yn"], 2)
        self.assertEqual(summary["predicates"], 2)
        self.assertEqual(summary["phrases"], 2)

    def test_sharded_groups_cannot_split_or_repeat_an_act(self):
        for change in [
            {"predicate": "새롭다"},
            {"number": 0},
            {"label": 1},
            {"text": "누가 알려줘요"},
            {"text": "누가 가요!"},
            {"label": 7},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                ps.inventory([self.records[0], replace(self.records[1], **change)])

    def test_opaque_holdout_contains_no_group_or_act_metadata(self):
        a = ps.manifest(self.records, "FEMALE")
        b = ps.manifest(self.records[::-1], "FEMALE")
        self.assertEqual(a, b)
        self.assertEqual(set(a[0]), {"key", "file"})
        self.assertNotEqual(a, ps.manifest(self.records, "MALE"))
        self.assertEqual(len({x["key"] for x in a}), 5)
        self.assertTrue(all(len(x["key"]) == 64 for x in a))
        self.assertEqual(ps.other("MALE"), "FEMALE")
        with self.assertRaises(ValueError):
            ps.other("unknown")

    def test_blank_predicate_does_not_allocate_a_new_split(self):
        info = [
            {"A": "가르쳐 주다", "C": "누가 가르쳐 줘", "D": "s", "E": "statement"},
            {"A": "teach", "C": "누가 가르쳐 줘", "D": "yn", "E": "question"},
        ]
        recording = [
            {"A": str(i), "B": row["C"], "C": row["D"], "D": row["E"]}
            for i, row in enumerate(info)
        ]
        samples = ps.read_rows(info, recording)
        self.assertEqual([x.predicate for x in samples], ["가르쳐주다"] * 2)
        with self.assertRaises(ValueError):
            ps.read_rows(info, recording[::-1])
        with self.assertRaises(ValueError):
            ps.read_rows(info, [recording[0], {**recording[1], "C": "r"}])
        with self.assertRaises(ValueError):
            ps.read_rows(info, recording[:1])

    def test_recording_codes_cannot_be_derived_from_numerical_ids(self):
        shifted = [replace(r, label=(r.label + 1) % 7) for r in self.records]
        self.assertEqual(ps.manifest(self.records, "MALE"), ps.manifest(shifted, "MALE"))

    def test_ledger_rejects_replacing_a_seal(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "count.json"
            ps.write_json(path, {"count": 5})
            ps.write_json(path, {"count": 5})
            self.assertEqual(ps.checked(path, ps.digest(path))["count"], 5)
            with self.assertRaises(ValueError):
                ps.checked(path, "0" * 64)
            with self.assertRaises(ValueError):
                ps.write_json(path, {"count": 4})
