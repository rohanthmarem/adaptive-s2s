import csv
import io
import unittest

from scripts import policy_sina_build as original
from scripts import policy_sina_pack as pack
from scripts import policy_sina_targets as targets


def source(scores):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(original.HEADER)
    rows = []
    audit = {"csif": {}, "sicv": {}}
    for i, value in enumerate(scores):
        speaker = f"P-{80 + i}"
        record = f"00{i}_{speaker}_f_S-3_PS-M"
        sentence = 4 if i == 1 else 3
        writer.writerow([record, speaker, "female", "unused", f"S-{sentence}", "PS-M", "unused", value, "unused"])
        for source_map in audit.values():
            source_map[record] = i == 1
        rows.append({
            "record": pack.private_id("record", record),
            "speaker": pack.private_id("speaker", speaker),
            "sentence": sentence,
            "style": "PS-M",
        })
    return stream.getvalue().encode(), rows, audit


class TargetTests(unittest.TestCase):
    def test_unrequested_scores_remain_opaque_and_fit_order_is_preserved(self):
        raw, rows, _ = source([-0.5, "held_do_not_parse", 0.0])
        y = targets.ratings(raw, [rows[2], rows[0]])
        self.assertEqual(y.tolist(), [0.0, -0.5])
        with self.assertRaisesRegex(ValueError, "Nonnumeric"):
            targets.ratings(raw, rows)

    def test_class_evidence_and_ambiguous_script_are_only_joined_for_the_evaluation(self):
        raw, rows, audit = source([-0.5, 0.8, 0.0])
        y, index, summary = targets.ratings(raw, [rows[1], rows[0], rows[2]], audit)
        self.assertEqual(index, 0)
        self.assertEqual(y.tolist(), [0.8, -0.5, 0.0])
        self.assertFalse(any(summary.values()))
        key = next(iter(audit["csif"]))
        audit["csif"][key] = True
        y, index, summary = targets.ratings(raw, rows, audit)
        self.assertEqual(index, 1)
        self.assertEqual(summary, {
            "csif_disagreements": 1, "sicv_disagreements": 0, "partition_class_disagreements": 1,
        })
        with self.assertRaisesRegex(ValueError, "scope"):
            targets.ratings(raw, rows[:2], audit)

    def test_structure_corruption_nonfinite_and_incomplete_targets_fail(self):
        raw, rows, _ = source([-0.3, 0.6])
        with self.assertRaises(ValueError):
            targets.ratings(raw, [rows[0], rows[0]])
        with self.assertRaises(ValueError):
            targets.ratings(raw, [rows[1] | {"style": "PS-X"}])
        with self.assertRaises(ValueError):
            targets.ratings(raw, [rows[1] | {"record": "not_present"}])
        with self.assertRaises(ValueError):
            targets.ratings(raw.replace(b"0.6", b"nan"), rows)
