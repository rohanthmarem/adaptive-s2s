from __future__ import annotations

import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from decode_live_asr_gamma import diagnostics as d

from inkling_duplex.speech import RecognizedSpeech


def scripts(a, b):
    if not a:
        yield "I" * len(b)
        return
    if not b:
        yield "D" * len(a)
        return
    for x in scripts(a[:-1], b[:-1]):
        yield x + ("=" if a[-1] == b[-1] else "S")
    for x in scripts(a[:-1], b):
        yield x + "D"
    for x in scripts(a, b[:-1]):
        yield x + "I"


class EditTests(unittest.TestCase):
    def test_edit_budgets_and_tail_bounds_match_all_paths(self):
        seq = [a for n in range(4) for a in itertools.product(("we", "uh"), repeat=n)]
        for a, b in itertools.product(seq, seq):
            ops = list(scripts(a, b))
            distance = min(len(x.replace("=", "")) for x in ops)
            opt = [x for x in ops if len(x.replace("=", "")) == distance]
            result = d.edits(a, b)
            d.verify_edits({"ref": len(a), "hyp": len(b), "edits": distance}, result)
            for letter, kind in (("D", "missing"), ("I", "extra")):
                ending = [len(x) - len(x.rstrip(letter)) for x in opt]
                self.assertEqual(result["trailing_" + kind + "_min"], min(ending))
                self.assertEqual(result["trailing_" + kind + "_max"], max(ending))

    def test_exact_counts_expose_orphaned_tails(self):
        heard = d.edits(["we", "had", "it"], ["we", "have", "it", "for", "you"])
        self.assertEqual(
            [heard[k] for k in ("substitutions", "insertions", "deletions", "trailing_extra_min")],
            [1, 2, 0, 2],
        )
        self.assertEqual(heard["last_word_retained"], 1)
        self.assertEqual(heard["last_word_ends_transcript"], 0)
        dropped = d.edits(["yeah", "uh", "no"], ["yeah"])
        self.assertEqual(dropped["trailing_missing_min"], 2)
        self.assertEqual(dropped["last_word_retained"], 0)
        repeated = d.edits(["uh"], ["uh", "uh"])
        self.assertEqual((repeated["trailing_extra_min"], repeated["trailing_extra_max"]), (0, 1))

    def test_detects_contradictory_exports(self):
        counts = {"edits": 1, "hyp": 2, "ref": 1}
        truth = d.edits(["oh"], ["oh", "yeah"])
        for changed in [
            {"trailing_extra": 2},
            {"deletions": 1},
            {"insertions": 0},
            {"forced_extra_turns": 0},
        ]:
            with self.assertRaises(ValueError):
                d.verify_edits(counts, truth | changed)

    def test_character_control_uses_only_the_hypothesis_and_duration(self):
        text = "I can see."
        result = d.character_clock(text, 7)
        self.assertEqual(result.text, text)
        self.assertEqual(result.words, (("I", 0.0, 1.0), ("can", 1.0, 4.0), ("see.", 4.0, 7.0)))
        self.assertEqual(d.character_clock("3:15", 3).words, ())


class PositionTests(unittest.TestCase):
    def observation(self, text, words):
        signal = {
            "start": 16000,
            "stop": 48000,
            "words": [
                ("uh", 1600, 4160),
                ("we", 4800, 9600),
                ("can", 11200, 16000),
                ("go", 17600, 19200),
                ("now", 20800, 30400),
            ],
        }
        speech = RecognizedSpeech(text, tuple(words))
        counts, _ = d.score(signal, speech)
        positions = d.reference_positions(signal, speech)
        d.verify_positions(counts, positions)
        return {"id": "x", "counts": counts, "positions": positions}

    def test_winning_extra_words_does_not_raise_conditional_alignment(self):
        live = self.observation(
            "Uh we can now", [("Uh", 0.1, 0.26), ("we", 0.3, 0.6), ("can", 0.7, 1), ("now", 1, 2.3)]
        )
        other = self.observation(
            "we can go now", [("we", 0.3, 0.7), ("can", 0.78, 1), ("go", 1.1, 1.2), ("now", 1.3, 1.9)]
        )
        paired = d.common_words([live], [other])
        self.assertEqual(paired["matched_by_both"], 3)
        self.assertEqual(paired["timed_by_both"], 2)
        self.assertEqual(paired["baseline_edge_on_shared"], 2)
        self.assertEqual(paired["candidate_edge_on_shared"], 2)
        self.assertEqual(paired["baseline_edge_on_timed"], 2)
        self.assertEqual(paired["candidate_edge_on_timed"], 1)
        self.assertEqual(paired["paired_edge_hits"], 1)
        self.assertEqual(paired["lost_fillers"], 1)
        self.assertEqual(paired["gained_short"], 1)
        self.assertEqual(paired["lost_short"], 1)
        with self.assertRaises(ValueError):
            d.common_words([live], [other | {"id": "mismatch"}])

    def test_missing_alignments_never_drop_matches(self):
        a = self.observation("Uh we can go now", ())
        b = self.observation("go", [("go", 1.1, 1.2)])
        paired = d.common_words([a], [b])
        self.assertEqual(paired["matched_by_both"], 1)
        self.assertEqual(paired["timed_by_both"], 0)
        self.assertEqual(paired["candidate_edge_on_shared"], 1)
        self.assertEqual(paired["baseline_edge_on_shared"], 0)
        for key, mask in [("matched", 32), ("both", 1), ("alignment_count", -1), ("fillers", False)]:
            with self.assertRaises(ValueError):
                d.verify_positions(b["counts"], b["positions"] | {key: mask})
