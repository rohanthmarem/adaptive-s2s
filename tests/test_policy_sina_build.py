import csv
import io
import json
import unittest
import zipfile
from unittest.mock import patch

from scripts import policy_sina_build as build
from scripts import policy_sina_match as match


REFERENCE = {
    "table_1_clips": 12, "speakers": 3, "scripts": 2,
    "utterances_section_2_3": [6, 6],
    "styles": ["monotonic", "stress", "slow", "fast"],
    "CSIF": {"order": ["train", "validation", "test"], "speakers": [1, 1, 1], "clips": [4, 4, 4]},
    "SICV": {"order": [1, 2, 3], "speakers": [1, 1, 1], "clips": [4, 4, 4]},
}


def archive(entries):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as out:
        for name, value in entries:
            out.writestr(name, value)
    return zipfile.ZipFile(buffer)


def synthetic(swap=False):
    waves = []
    parts = []
    data = io.StringIO(newline="")
    table = csv.writer(data)
    table.writerow(build.HEADER)
    for person, name in enumerate(("train", "val", "test")):
        groups = [[], []]
        for i, style in enumerate(("Mono", "Stress", "Slow", "Fast")):
            number = 100 * (person + 1) + i
            record = f"{number}_{name}"
            waves.append(("wavs/" + record + ".wav", b"census_never_decodes_this"))
            groups[(i + swap) % 2].append(str(number))
            table.writerow([
                record, f"hidden_{person}", "secret", "secret",
                i // 2 + 1, style, "forbidden", "never cast" if swap else "opaque", "with,comma",
            ])
        for group, tag in zip(groups, ("NS", "S"), strict=True):
            for prefix in (f"C-SIF/{name}", f"SICV/fold{3 - person}"):
                parts.append((f"{prefix}-{tag}.csv", "\r\n".join(group) + "\r\n"))
    return data.getvalue().encode(), waves, parts


def bind(content):
    meta, waves, parts = content
    with archive(waves) as audio, archive(parts) as folds:
        return build.bind(meta, audio, folds, REFERENCE)


class BindingTests(unittest.TestCase):
    def test_same_bijective_join_after_changing_part_membership_and_all_outcome_fields(self):
        rows, result = bind(synthetic())
        self.assertEqual(result["issues"], [])
        self.assertEqual(len(rows), 12)
        self.assertEqual(result["join"]["key"], "numeric")
        self.assertEqual([row.sicv for row in rows], [3] * 4 + [2] * 4 + [1] * 4)
        self.assertEqual([row.csif for row in rows], ["train"] * 4 + ["validation"] * 4 + ["test"] * 4)
        data, waves, parts = synthetic(True)
        self.assertEqual(bind((data, waves[::-1], parts[::-1])), (rows, result))
        for private in ("opaque", "hidden_", "secret", "forbidden", "_train.wav"):
            self.assertNotIn(private, json.dumps(result))
        self.assertNotIn("opaque", str(rows))
        self.assertEqual(result["coverage"]["all"]["cross_style_pairs"], 6)

    def test_non_bijective_join_or_unknown_schema_stops(self):
        data, waves, parts = synthetic()
        for modified in (
            (data, waves[:-1], parts),
            (data, waves + [("extra.wav", b"")], parts),
            (data.replace(b"Mono", b"unknown"), waves, parts),
            (data.replace(b"101_train", b"100_train"), waves, parts),
            (data, waves, [(k, v.replace("101", "103")) for k, v in parts]),
        ):
            rows, result = bind(modified)
            self.assertFalse(rows)
            self.assertTrue(result["issues"])
        with self.assertRaises(ValueError):
            bind((data.replace(b"sentence_type", b"rating"), waves, parts))
        with self.assertRaises(ValueError):
            bind((data, waves, parts[:-1]))

    def test_no_partial_or_ambiguous_numeric_alignment(self):
        metadata = [("007_train.wav", ("person", 1, "fast"))]
        folds = {"csif": [("7", "train")], "sicv": [("7", 2)]}
        for names in (["7_test.wav"], ["7.wav", "007.wav"], ["unfamiliar7.wav"]):
            self.assertFalse(match.join(metadata, names, folds)[0])
        rows, _ = match.join(metadata, ["7_train.wav"], folds)
        self.assertEqual(rows[0].member, "7_train.wav")
        direct = {"csif": [("007_train", "train")], "sicv": [("007_train.wav", 2)]}
        self.assertEqual(match.join(metadata, ["007_train.wav"], direct)[1]["key"], "stem")

    def test_freeze_rejects_changed_census_before_decoding(self):
        from contextlib import nullcontext

        with (
            patch.object(build.common, "receipt", return_value=({"changed": True}, "receipt")),
            patch.object(build, "bound", return_value=nullcontext((None, [1], {"issues": []}))),
            patch.object(build.pack, "materialize") as materialize,
        ):
            with self.assertRaisesRegex(ValueError, "census changed"):
                build.freeze()
            materialize.assert_not_called()
