import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scripts.utterance_boundary.gold import DATA, Passage, golden, source, trailing_space, treebank
from scripts.utterance_boundary.positions import compare, outputs, reference_step, sites
from scripts.utterance_boundary.recall import ORIGINAL, SHARED, collect, paired, score_site
from scripts.utterance_boundary.replay import CHUNKS


class ReferenceTest(unittest.TestCase):
    def test_paragraphs_do_not_cross_document_or_block_boundaries(self):
        raw = "\n\n".join([
            "# newdoc id = doc1\n# newpar\n# text = We can go.\n1\tgo.\tSpaceAfter=No",
            "# text = Will you?\n1\tyou?\t_",
            "# newpar id = p2\n# text = I can wait.\n1\twait.\t_",
            "# newdoc id = doc2\n# text = Okay.\n1\tOkay.\t_",
        ])
        a, b, c = treebank(raw)
        self.assertEqual(a.text, "We can go.Will you?")
        self.assertEqual(b.text, "I can wait.")
        self.assertEqual(c.text, "Okay.")
        self.assertEqual(sites(a)[0][0].kind, "unspaced")
        self.assertEqual(sites(b)[0], ())

    def test_spacing_belongs_to_surface_token(self):
        lines = ["1-2\tcan't\tSpaceAfter=No", "1\tca\t_", "2\tn't\t_", "2.1\tx\t_"]
        self.assertEqual(trailing_space(lines), "")
        self.assertEqual(trailing_space(lines + ["3\tgo\t_"]), " ")
        with self.assertRaises(ValueError):
            trailing_space(["1\tend\tSpacesAfter=\\p"])

    def test_source_digest_checked_before_reading_examples(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / Path(DATA["golden"][0]).name).write_text("GOLDEN_EN_RULES = []")
            with self.assertRaises(ValueError):
                source(folder, "golden")

    def test_golden_is_literal_only_and_uses_exact_original_spacing(self):
        a, = golden("GOLDEN_EN_RULES = [('A. B.', ['A.', 'B.'])]")
        self.assertEqual(a.parts, ("A.", "B."))
        with self.assertRaises(ValueError):
            list(golden("GOLDEN_EN_RULES = [('A.  B.', ['A.', 'B.'])]"))
        with self.assertRaises(ValueError):
            list(golden("GOLDEN_EN_RULES = len(['bad'])"))

    def test_offsets_survive_markup_normalization_and_abbreviations(self):
        p = Passage(("**Ask** Dr.  Kim.", "“Can you?”", "Yes."), (" ", " "), ("A", "A", "B"))
        (h, q, r), _ = sites(p)
        self.assertEqual(h.offset, len("Ask Dr. Kim."))
        self.assertEqual(h.character, p.text.index("“"))
        self.assertIn("same_speaker", h.tags)
        self.assertNotIn("same_speaker", q.tags)
        self.assertIn("question", q.tags)
        self.assertIn("closed_quote", q.tags)
        self.assertIn("title", r.tags)
        self.assertEqual(r.offset, len("Ask Dr."))
        self.assertEqual(r.kind, "internal")

    def test_punctuation_only_neighbors_are_outside_both_denominators(self):
        p = Passage.spaced(("We can go.", "!", "You first"))
        self.assertEqual(sites(p), ((), {len("We can go."), len("We can go. !")}))
        x, = sites(Passage.spaced(("Hello there", "How are you?")))[0]
        self.assertEqual(x.kind, "unmarked")


class RecallTest(unittest.TestCase):
    def observe(self, parts, mode="pieces", cap=0):
        p = Passage.spaced(parts)
        clocks, paths, idle = compare(p, mode, cap)
        indexed, _ = sites(p)
        before, after, delta = Counter(), Counter(), Counter()
        for site in indexed:
            due, eos = reference_step(site, clocks), len(clocks) + 1
            score_site(before, site, paths[ORIGINAL], due, eos)
            score_site(after, site, paths[SHARED], due, eos)
            paired(delta, site, paths[ORIGINAL], paths[SHARED], due, eos, paths["candidate_legacy"])
        return before, after, delta, paths, idle

    def test_fix_and_omission_are_separate_even_in_the_same_passage(self):
        for mode in CHUNKS:
            a, b, d, paths, _ = self.observe(("Ask Dr. Quinn about her Ph.D.", "She just graduated."), mode)
            self.assertEqual((a["internal"], a["false"], b["false"]), (1, 1, 0))
            self.assertEqual((a["terminal"], a["on_time"], b["omitted"]), (1, 1, 1))
            self.assertEqual((d["fixed"], d["lost"]), (1, 1))
            self.assertEqual((d["fixed_by_renderer"], d["lost_to_renderer"]), (1, 1))
            self.assertGreater(b["wait_sum"], 0)
            self.assertFalse(any(path.changed_words or path.changed_text for path in paths.values()))

    def test_one_event_numeric_lookahead_depends_on_chunking(self):
        a, b, d, _, _ = self.observe(("Choose step 5.", "Then stop."), "characters")
        self.assertEqual((a["on_time"], b["late_one"], b["omitted"]), (1, 1, 0))
        self.assertEqual((d["lost"], d["later_kept"]), (0, 1))
        _, b, d, _, _ = self.observe(("Choose step 5.", "Then stop."))
        self.assertEqual((b["on_time"], d["later_kept"]), (1, 0))

    def test_downstream_break_is_late_even_if_no_text_is_lost(self):
        _, _, _, paths, _ = self.observe(("Yes.", "I am ready."))
        self.assertFalse(paths["current"].edges)
        self.assertEqual(paths[ORIGINAL].silence, (4,))
        self.assertGreater(paths[ORIGINAL].edges[4], 2)
        separate = outputs([("Yes.", 2), ("I am ready.", 8)], "Yes. I am ready.", True)
        self.assertEqual(separate.silence, ())
        self.assertEqual(separate.edges, {4: 2})

    def test_only_lexical_submissions_become_renderer_calls(self):
        r = outputs([("Here now. ! Go away.", 8)], "Here now. ! Go away.", False)
        self.assertTrue(r.changed_text)
        self.assertFalse(r.changed_words)
        self.assertEqual(r.ends, (9, 20))
        self.assertEqual(r.silence, (9,))

    def test_eos_confirmation_and_speculation_are_distinct(self):
        _, _, _, _, idle = self.observe(("I can help.",))
        self.assertEqual(idle["candidate"]["bare"], ("preview", True))
        self.assertEqual(idle["candidate"]["space"], ("confirmed", False))
        _, _, _, _, idle = self.observe(("She earned a Ph.D.",))
        self.assertEqual(idle["candidate"]["space"], ("held", True))
        self.assertEqual(idle["current"]["space"], ("confirmed", False))
        _, _, _, _, idle = self.observe(("We can wait.", "The number is 3."))
        self.assertEqual(idle["candidate"]["space"], ("held", False))

    def test_paired_accounting_under_every_chunk_schedule_and_cap(self):
        records = list(collect("diagnostic", None))
        for mode in CHUNKS:
            for cap in (0, 4):
                subset = [r for r in records if (r.get("mode"), r.get("cap"), r.get("group")) == (mode, cap, "all")]
                def stats(table, arm):
                    item, = (r for r in subset if (r["table"], r["arm"]) == (table, arm))
                    return Counter(item)
                a, b, d = stats("accuracy", ORIGINAL), stats("accuracy", SHARED), stats("paired", SHARED)
                self.assertEqual(a["terminal"], b["terminal"])
                self.assertEqual(a["internal"], b["internal"])
                self.assertEqual(a["false"] - b["false"], d["fixed"] - d["introduced"])
                self.assertEqual(b["omitted"] - a["omitted"], d["lost"] - d["recovered"])
                self.assertEqual(a["on_time"] - b["on_time"], d["lost_immediate"] - d["gained_immediate"])
                self.assertEqual(a["word_changes"] + b["word_changes"], 0)
