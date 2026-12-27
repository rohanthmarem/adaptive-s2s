import json
import sys
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_floor_data import (
    EXPERIMENT,
    FEEDBACK,
    INVENTORY,
    STARTERS,
    Word,
    candidates,
    digest,
    line,
    micros,
    normalize,
    window,
    words,
)
from reasoning_floor_labels import Label, consequences, labels, linked_words


class FloorDataTests(unittest.TestCase):
    def setUp(self):
        self.a = Word("a", "speaker1", "project", 100_000, 400_000)
        self.b = Word("b", "speaker2", "yeah", 600_000, 991_000)

    def eligible(self, seq):
        return list(candidates(seq, 160000, Counter()))

    def test_word_end_is_the_cutoff(self):
        self.assertEqual(self.eligible([self.a, self.b]), [(1, self.b)])
        more = Word("c", "speaker2", "project", 999_000, 1_400_000)
        self.assertEqual(self.eligible([self.a, self.b, more]), [(1, self.b)])
        self.assertEqual(consequences([self.a, self.b, more], 1), (False, True, False))

    def test_no_elliptical_consent(self):
        self.assertEqual(Label(9, "", True).role, 2)
        self.assertEqual(Label(1, "", True).role, 0)
        for act in (5, 8, 11, 13):
            self.assertEqual(Label(act, "", True).role, 3)
            self.assertTrue(Label(act, "", True).question)
        for act in (-1, 0, 4, 6, 7, 12, 14, 15, 16):
            self.assertEqual(Label(act, "", False).role, 3)
        for act in (2, 3):
            self.assertEqual(Label(act, "", False).role, 1)

    def test_duration_and_same_side_cut(self):
        self.assertFalse(self.eligible([self.b]))
        self.assertFalse(self.eligible([self.a, replace(self.b, end=719_999)]))
        self.assertFalse(self.eligible([self.a, replace(self.b, end=1_880_001)]))
        self.assertFalse(self.eligible([self.a, replace(self.b, text="there")]))
        ongoing = replace(self.a, speaker=self.b.speaker, end=400_001)
        self.assertFalse(self.eligible([self.a, ongoing, self.b]))
        self.assertTrue(self.eligible([self.a, replace(ongoing, end=400_000), self.b]))

    def test_timestamps_and_words(self):
        self.assertEqual(micros("1.0000019"), 1_000_001)
        self.assertEqual(micros("0.2"), 200_000)
        self.assertEqual(micros("-1"), -1)
        self.assertEqual(micros(None), -1)
        self.assertEqual(normalize("Mm-hmm?"), "mmhmm")
        self.assertEqual(normalize("’Kay"), "kay")

    def test_ticks_are_not_right_padded_or_cross_boundary(self):
        for start in (80_000, 80_001, 99_999):
            for duration in (120_000, 181_999, 1_280_000):
                word = replace(self.b, start=start, end=start + duration)
                left, right = word.span
                self.assertGreaterEqual((left - 1) * 20_000, word.start)
                self.assertLessEqual(right * 20_000, word.end)
                self.assertLess(word.end - right * 20_000, 20_000)
                self.assertGreater(right - left, 0)
                self.assertEqual((right - left) % 4, 0)

    def test_windows_opaque_and_label_free(self):
        row = {"meeting": "Dummy", "part": "fit", "label": 1}
        record = window(row, self.b)
        self.assertEqual(
            set(record), {"meeting", "id", "split", "start_frame", "end_frame"}
        )
        self.assertNotIn("yeah", line(record))
        self.assertNotIn("speaker2", line(record))

    def test_wrong_split_before_xml(self):
        source = Mock()
        with self.assertRaises(ValueError):
            words(source, {"split": "test"}, Counter())
        with self.assertRaises(ValueError):
            labels(source, {"split": "test", "part": "fit"}, released=True)
        for split in ("train", "validation"):
            with self.assertRaises(ValueError):
                labels(source, {"split": split, "part": "evaluation"})
        source.read.assert_not_called()

    def test_dialogue_references_resolve_inclusive_ids(self):
        node = ElementTree.fromstring("""<words xmlns:n="http://nite.sourceforge.net/">
        <w n:id="w1"/><w n:id="w2"/><w n:id="w3"/><w n:id="w4"/></words>""")
        acts = ElementTree.fromstring("""<acts xmlns:n="http://nite.sourceforge.net/">
        <dact n:id="one"><n:pointer role="da-aspect" href="#id(ami_da_9)"/>
        <n:child href="#id(w1)..id(w2)"/><n:child href="#id(w4)"/></dact></acts>""")
        result = dict(linked_words(node, acts, {"one"}))
        self.assertEqual(list(result), ["w1", "w2", "w4"])
        self.assertTrue(all(v.linked and v.role == 2 for v in result.values()))
        acts[0][1].set("href", "#id(w4)..id(w1)")
        with self.assertRaises(ValueError):
            list(linked_words(node, acts, set()))

    def test_registration(self):
        data = json.loads((EXPERIMENT / "reasoning_floor_protocol.json").read_text())
        self.assertEqual(set(data["admission"]["feedback"]), FEEDBACK)
        self.assertEqual(set(data["admission"]["other_starters"]), STARTERS)
        self.assertEqual(digest(INVENTORY), data["inputs"]["inventory_sha256"])
        counts = json.loads(INVENTORY.read_text())["counts"]
        self.assertEqual(counts["evaluation"]["eligible"], 5304)
        self.assertEqual(counts["evaluation"]["feedback"], 4220)
        self.assertEqual(counts["evaluation"]["speakers"], 28)
        self.assertEqual(counts["evaluation"]["teams"], 7)
