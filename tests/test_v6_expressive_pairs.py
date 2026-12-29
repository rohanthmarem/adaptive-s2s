import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import v6_expressive_pairs as pairs


PRIMARY = ("default", "confused", "sad")
EXTENDED = (*PRIMARY, "happy")


def readings(actor, text, start=1, styles=EXTENDED):
    return [f"{actor}_{style}_{start + index:05d}\t{text}" for index, style in enumerate(styles)]


def blob_pin(data):
    header = b"blob %d\0" % len(data)
    return {"bytes": len(data), "git_blob": hashlib.sha1(header + data).hexdigest(), "revision": "fixture"}


class Transcripts(unittest.TestCase):
    def test_rejects_wrong_bytes_size_and_symlink(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "transcripts"
            data = b"ex01_sad_00001\tWords\n"
            pin = blob_pin(data)
            for variant in (data[:-1], data + b"\n", data.replace(b"sad", b"mad")):
                with self.subTest(variant=variant), self.assertRaises(ValueError):
                    path.write_bytes(variant)
                    pairs.verified_transcripts(path, pin)
            path.write_bytes(data)
            alias = path.with_name("alias")
            alias.symlink_to(path)
            with self.assertRaises(ValueError):
                pairs.verified_transcripts(alias, pin)
            with self.assertRaises(ValueError):
                pairs.verified_transcripts(path, dict(pin, git_blob=hashlib.sha1(data).hexdigest()))

    def test_structural_corruption_and_duplicate_uids(self):
        for line in (
            "",
            "ex01_default_00001",
            "ex01_default_00001\t",
            "ex01_default_00001\tWords\textra",
            "ex01_default_1\tWords",
            "ex05_default_00001\tWords",
            "ex01_unknown_00001\tWords",
            "ex01_confused_00001.wav\tWords",
            "ex01_happy_00001\tDifferent",
        ):
            with self.subTest(line=line), self.assertRaises(ValueError):
                pairs.collect(["ex01_happy_00001\tWords", line])

    def test_cli_masked_census_with_reversed_order_and_no_audio(self):
        lines = [line for actor in pairs.ACTORS for line in readings(actor, f"Secret {actor}")]
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "text"
            panels = []
            for order in (lines, lines[::-1]):
                data = ("\r\n".join(order) + "\r\n").encode()
                source.write_bytes(data)
                output = io.StringIO()
                with patch.dict(pairs.SPEC, {"transcripts": blob_pin(data)}), redirect_stdout(output):
                    pairs.main(["census", str(source)])
                result = json.loads(output.getvalue())
                self.assertNotIn("Secret", output.getvalue())
                self.assertNotIn("ex01_default_", output.getvalue())
                self.assertEqual(result["transcripts_sha256"], hashlib.sha256(data).hexdigest())
                self.assertFalse(result["audio_verified"])
                panels.append(result["panels"])
            self.assertEqual(panels[0], panels[1])
            primary, extended = panels[0]["primary"], panels[0]["extended"]
            self.assertEqual((primary["clips"], extended["clips"]), (12, 16))
            self.assertTrue(primary["four_folds_available"])
            self.assertEqual(primary["folds"]["ex01"]["train"], 3)


class Matching(unittest.TestCase):
    def test_same_words_different_id_suffixes_and_extra_styles(self):
        rows = readings("ex02", "A  phrase.", 10)
        rows.extend(readings("ex02", "A  phrase.", 10, ("default_emphasis", "default_essentials", "laughing")))
        rows.extend(readings("ex02", "<breath> A  phrase.", 20))
        rows.extend(readings("ex02", "...", 30))
        takes, summary = pairs.collect(rows)
        groups, _ = pairs.matched(takes, PRIMARY)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].recordings, ("ex02_default_00010", "ex02_confused_00011", "ex02_sad_00012"))
        self.assertEqual(summary["excluded_rows"], {"other_style_or_substyle": 3, "marked_or_nonlexical": 8})

    def test_never_joins_across_speakers_or_normalizes_for_matching(self):
        for other in ("a phrase", "A phrase!", "A  phrase", "A [phrase]", "A <breath> phrase"):
            lines = ["ex01_default_00001\tA phrase", "ex01_confused_00001\tA phrase",
                     f"ex01_sad_00001\t{other}", "ex02_sad_00001\tA phrase"]
            with self.subTest(other=other):
                takes, _ = pairs.collect(lines)
                self.assertEqual(pairs.matched(takes, PRIMARY)[0], [])

    def test_duplicate_required_take_excludes_whole_group(self):
        rows = readings("ex01", "Words") + ["ex01_sad_00999\tWords"]
        for styles in (PRIMARY, EXTENDED):
            summary = pairs.summarize(pairs.collect(rows)[0], styles)
            self.assertEqual(summary["ambiguous_complete"], 1)
            self.assertEqual(summary["groups"], 0)
            self.assertFalse(summary["four_folds_available"])

    def test_missing_or_duplicate_happy_does_not_remove_triplets(self):
        rows = readings("ex01", "One", styles=PRIMARY) + readings("ex01", "Two", 10)
        rows += ["ex01_happy_00456\tTwo"]
        takes, _ = pairs.collect(rows)
        self.assertEqual(pairs.summarize(takes, PRIMARY)["groups"], 2)
        extended = pairs.summarize(takes, EXTENDED)
        self.assertEqual(extended["groups"], 0)
        self.assertEqual(extended["ambiguous_complete"], 1)
        self.assertEqual(extended["missing_style"], 1)

    def test_leave_one_actor_out_also_removes_lexical_variants_from_training_only(self):
        rows = readings("ex01", "Café au lait!") + readings("ex01", "Other.", 10)
        rows += readings("ex02", "CAFE-au-lait") + readings("ex02", "Unique", 10)
        rows += readings("ex03", "Other.") + readings("ex04", "Different.")
        takes, _ = pairs.collect(rows)
        groups, _ = pairs.matched(takes, EXTENDED)
        train, held = pairs.fold(groups, "ex01")
        self.assertEqual([g.actor for g in held], ["ex01", "ex01"])
        self.assertEqual([g.actor for g in train], ["ex02", "ex04"])
        self.assertFalse({g.family for g in train} & {g.family for g in held})
        self.assertEqual(pairs.summarize(takes, EXTENDED)["folds"]["ex01"]["purged"], 2)
        self.assertFalse(pairs.summarize(takes, EXTENDED)["four_folds_available"])
        all_held = [g for actor in pairs.ACTORS for g in pairs.fold(groups, actor)[1]]
        self.assertCountEqual(groups, all_held)


class Inventory(unittest.TestCase):
    def test_only_verified_bytes_count_against_transfer(self):
        first, second = b"one fake shard", b"another fake shard"
        meta = {"revision": "fixture", "total_bytes": len(first) + len(second),
                "sha256": [hashlib.sha256(data).hexdigest() for data in (first, second)]}
        with tempfile.TemporaryDirectory() as root, patch.dict(pairs.SPEC, {"parquet": meta}):
            directory = Path(root)
            (directory / "train-00000-of-00012.parquet").write_bytes(first)
            preview = pairs.inventory(directory, False)
            self.assertEqual(preview["verified_bytes"], 0)
            self.assertEqual(preview["shards"][0]["state"], "unchecked")
            partial = pairs.inventory(directory, True)
            self.assertFalse(partial["all_verified"])
            self.assertEqual(partial["bytes_not_verified"], len(second))
            path = directory / "speech_1.parquet"
            path.write_bytes(bytes(len(second)))
            (directory / "speech_1.ok").touch()
            with self.assertRaisesRegex(ValueError, "sparse"):
                pairs.inventory(directory, True)
            path.write_bytes(second)
            self.assertTrue(pairs.inventory(directory, True)["all_verified"])
            meta["total_bytes"] += 1
            with self.assertRaisesRegex(ValueError, "total"):
                pairs.inventory(directory, True)
