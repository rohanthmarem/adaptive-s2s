import json
import tempfile
import unittest
from pathlib import Path

from scripts.reasoning_direct_store import read, sha
from scripts.reasoning_styletalk import DESIGN, canonical, inspect_schema, table, train_schema
from scripts.reasoning_styletalk_stage import code, enforce, window


class TestSchema(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name).resolve()
        self.csv = (
            'context,current,reply,emotion,clip\n'
            'h1,"the, request",first,sad,a.wav\n'
            'h1,"the, request",second,cheerful,b.wav\n'
            'h1,"different",third,neutral,d.wav\n'
            'h2,"different",fourth,friendly,c.wav\n'
        ).encode()
        self.notice = b"MIT License\nCopyright Test"
        self.counts = dict(samples=4, contexts=3, sizes={"1": 2, "2": 1, "3": 0})
        self.config = {
            "schema": {"max_input_bytes": len(self.csv) + len(self.notice)},
            "population": {"train": self.counts},
            "source": {"notice": "Copyright Test", "metadata": {
                "train.csv": sha(self.csv), "LICENSE": sha(self.notice)
            }},
        }
        (self.source / "LICENSE").write_bytes(self.notice)
        (self.source / "train.csv").write_bytes(self.csv)

    def test_group_sizes_and_no_raw_content(self):
        record = train_schema(self.config, self.source)
        summary = record["profile"]
        self.assertTrue(summary["matches_sample_count"])
        self.assertEqual(summary["fields"]["emotion"]["types"], {"style": 4})
        self.assertEqual(summary["fields"]["clip"]["types"], {"audio_path": 4})
        self.assertEqual(summary["two_key_matches"], [["context", "current"]])
        self.assertEqual(summary["single_key_matches"], [])
        self.assertEqual(summary["fields"]["emotion"]["simple_styles"], ["cheerful", "friendly", "neutral", "sad"])
        for forbidden in ("request", "first", "a.wav", "different"):
            self.assertNotIn(forbidden, json.dumps(record))

    def test_single_key_and_unmatched_count(self):
        data = b"\xef\xbb\xbfg,id\r\n01,1\r\n01,2\r\n12,3\r\n14,4\r\n"
        summary = inspect_schema(data, self.counts | {"samples": 5})
        self.assertFalse(summary["matches_sample_count"])
        self.assertEqual(summary["single_key_matches"], ["g"])

    def test_preserve_language_and_punctuation(self):
        self.assertEqual(canonical("   cafe\u0301\tHere  \n"), "café Here")
        for text in ("we can't", "can we", "We can", "we can!", "we can?"):
            self.assertNotEqual(canonical("we can"), canonical(text))

    def test_no_resplitting_quoted_fields(self):
        fields, rows = table(b'head,index\n"one\ntwo, three",4\n')
        self.assertEqual(fields, ["head", "index"])
        self.assertEqual(rows, [("one two, three", "4")])

    def test_malformed_table(self):
        for data in (b"", b"h,h\n1,2", b"h,j\n1", b"h\n", b"h\n\0", b"h\n1,2", b"h!\n1"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                table(data)

    def test_extra_member_rejected(self):
        self.config["source"]["metadata"]["other"] = "x"
        with self.assertRaisesRegex(ValueError, "allowlist"):
            train_schema(self.config, self.source)

    def test_combined_bound(self):
        self.config["schema"]["max_input_bytes"] -= 1
        with self.assertRaisesRegex(ValueError, "source_size"):
            train_schema(self.config, self.source)

    def test_different_digest(self):
        (self.source / "train.csv").write_bytes(self.csv.replace(b"first", b"other"))
        with self.assertRaisesRegex(ValueError, "source_pin"):
            train_schema(self.config, self.source)

    def test_license_required(self):
        self.config["source"]["notice"] = "Other notice"
        with self.assertRaisesRegex(ValueError, "attribution"):
            train_schema(self.config, self.source)

    def test_redirect_rejected(self):
        item = self.source / "train.csv"
        actual = item.rename(self.source / "other")
        item.symlink_to(actual)
        with self.assertRaisesRegex(ValueError, "source_symlink"):
            train_schema(self.config, self.source)


class TestGuard(unittest.TestCase):
    def setUp(self):
        self.limits = read(DESIGN)["schema"]
        self.start, self.stop = window(self.limits)
        self.ok = dict(now=self.start, launching=True, available=8, level=1, growth=0, outs=0, peak=300)

    def test_boundaries(self):
        enforce(self.limits, **self.ok)
        enforce(self.limits, **(self.ok | dict(launching=False, available=7, now=self.stop - 0.01)))
        for change in [
            dict(now=self.start - 0.1), dict(now=self.stop), dict(level=2), dict(available=7.99),
            dict(launching=False, available=6.99), dict(peak=300.01), dict(growth=0.001), dict(outs=1)
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                enforce(self.limits, **(self.ok | change))

    def test_redact_errors(self):
        self.assertEqual(code(ValueError("tests")), "tests")
        self.assertEqual(code(ValueError("example name!")), "ValueError")

    def test_frozen_denominators(self):
        config = read(DESIGN)
        train, held = [config["population"][k] for k in ("train", "eval")]
        for split in (train, held):
            self.assertEqual(sum(split["sizes"].values()), split["contexts"])
            self.assertEqual(sum(int(k) * n for k, n in split["sizes"].items()), split["samples"])
        self.assertEqual(train["samples"], 1986)
        self.assertEqual(held["sizes"], {"1": 16, "2": 445, "3": 25})
        comparisons = sum(int(k)**2 * n for k, n in held["sizes"].items())
        self.assertEqual(comparisons, config["objective"]["total_unique_held_candidate_scores_per_arm"])
