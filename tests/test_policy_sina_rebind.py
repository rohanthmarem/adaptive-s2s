import csv
import io
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from scripts import policy_sina_rebind as amended


def synthetic():
    entries, names = [], []
    folds = {"csif": [], "sicv": []}
    for person, gender in enumerate(("female", "male", "female")):
        speaker = f"P-{80 + person}"
        for i, code in enumerate("MSLF"):
            serial = len(entries) + 1
            script = "S-4" if serial == 1 else f"S-{1 + i}"
            stale = "S-3" if serial == 1 else script
            stem = f"{serial:03d}_{speaker}_{gender[0]}_{stale}_PS-{code}"
            entries.append(amended.Entry(stem + ".wav", speaker, gender, script, "PS-" + code))
            name = stem.replace("_S-3_", "_S-43_") if serial == 1 else stem
            names.append("folder/" + name + ".wav")
            folds["csif"].append((stem, ("train", "validation", "test")[person]))
            folds["sicv"].append((stem + ".wav", 3 - person))
    return entries, names, folds


class RebindTests(unittest.TestCase):
    def test_independent_serial_join_and_only_official_grouping(self):
        entries, names, folds = synthetic()
        rows = amended.dual(entries, names[::-1], {k: v[::-1] for k, v in folds.items()})
        self.assertEqual(len(rows), 12)
        self.assertEqual(rows[0].sentence, 4)
        self.assertEqual(rows[0].style, "PS-M")
        self.assertEqual(rows[0].member, names[0])
        self.assertEqual((rows[0].csif, rows[0].sicv), ("train", 3))
        self.assertEqual({row.record for row in rows}, {r.record for r in entries})
        self.assertEqual({row.member for row in rows}, set(names))
        self.assertEqual(rows, amended.dual(entries[::-1], names, folds))
        with patch.object(amended, "reverse", return_value={}):
            with self.assertRaisesRegex(ValueError, "independent_joins"):
                amended.dual(entries, names, folds)

    def test_no_matching_by_elimination_or_other_unregistered_change(self):
        entries, names, folds = synthetic()
        for old, new in (
            ("S-43", "S-34"), ("S-43", "S-4"), ("S-43", "S-3"),
            ("PS-M", "PS-S"), ("001", "200"), ("P-80", "P-89"), ("_f_", "_m_"),
        ):
            with self.subTest(old=old, new=new):
                changed = [names[0].replace(old, new), *names[1:]]
                with self.assertRaises(ValueError):
                    amended.dual(entries, changed, folds)
        for change in (
            {"speaker": "P-81"}, {"gender": "male"}, {"sentence": "S-3"}, {"style": "PS-F"},
        ):
            with self.assertRaises(ValueError):
                amended.dual([replace(entries[0], **change), *entries[1:]], names, folds)
        with self.assertRaises(ValueError):
            amended.dual(entries, names[:-1], folds)

    def test_duplicate_serial_rejected_even_when_direct_stem_join_is_complete(self):
        entries, names, folds = synthetic()
        entries[1] = replace(entries[1], record=entries[1].record.replace("002", "001"))
        names[1] = names[1].replace("002", "001")
        for values in folds.values():
            values[1] = (values[1][0].replace("002", "001"), values[1][1])
        self.assertEqual(len(amended.primary(entries, names, folds)), len(entries))
        with self.assertRaisesRegex(ValueError, "serial"):
            amended.dual(entries, names, folds)

    def test_both_partition_families_must_match_exactly(self):
        for family in ("csif", "sicv"):
            entries, names, folds = synthetic()
            token, group = folds[family][0]
            folds[family][0] = (token.replace("S-3", "S-43"), group)
            with self.assertRaises(ValueError):
                amended.dual(entries, names, folds)

    def test_metadata_excludes_class_and_score_and_amendment_preserves_original(self):
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(amended.initial.HEADER)
        writer.writerow(["opaque", "P-80", "female", "private", "S-4", "PS-M", "blocked", "ignored", "private"])
        self.assertEqual(list(amended.read(output.getvalue().encode())), [
            amended.Entry("opaque", "P-80", "female", "S-4", "PS-M"),
        ])
        plan = json.loads(amended.common.checked(amended.PLAN, amended.PIN))
        counts = plan["observed_before_amendment"]
        self.assertEqual(sum(counts["style_counts"].values()), 912)
        self.assertEqual(sum(counts["sentence_id_counts"]), 912)
        self.assertEqual(plan["inherits_unchanged_except_as_below"]["protocol_sha256"], amended.common.PLAN_SHA)
