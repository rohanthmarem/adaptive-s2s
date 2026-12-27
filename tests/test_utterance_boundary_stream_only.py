import itertools
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from inkling_duplex.phrases import SENTENCE_END, WORD_END, PhraseSplitter
from scripts.utterance_boundary.development import cases
from scripts.utterance_boundary.fresh import development_source, lexical_gaps, validate_disjoint
from scripts.utterance_boundary.positions import outputs
from scripts.utterance_boundary.replay import CHUNKS, Case, Schedule, chunks, observe
from scripts.utterance_boundary.soft import SoftGuard
from scripts.utterance_boundary.stream_only import calls, forced


class SoftGuardTest(unittest.TestCase):
    def test_always_keep_a_hard_current_decision(self):
        for text in ('They met Dr. Kim.', 'Call J. P. later.', 'Is this right? More text.',
                     'They asked "Wait? Who?"', 'Pick the first one. 5 is next.',
                     'I received my Ph.D. Today I teach.', 'Please read 20 m. Proceed.'):
            for cap in (0, 4):
                old, new = (s(first_max_words=cap) for s in (PhraseSplitter, SoftGuard))
                self.assertEqual(old.feed(text + " "), new.feed(text + " "))

    def test_only_soft_breaks_can_move_and_only_forward(self):
        for cap in (0, 4):
            a, b = (s(first_max_words=cap) for s in (PhraseSplitter, SoftGuard))
            for case in cases():
                for match in WORD_END.finditer(case.text):
                    text = case.text[:match.end()]
                    before, after = a._cut(text), b._cut(text)
                    hard = any(m.end() == before for m in SENTENCE_END.finditer(text))
                    if before < 0 or hard:
                        self.assertEqual(before, after)
                    else:
                        self.assertTrue(after < 0 or after >= before)
                        if len(WORD_END.findall(text[before:])) >= 4:
                            self.assertGreater(after, 0)

    def test_after_first_phrase_is_unmodified(self):
        stream = SoftGuard(first_max_words=4)
        self.assertEqual(stream.feed("Are you ready? "), ["Are you ready?"])
        self.assertEqual(stream.feed('Read the price $ 42, '), [])
        self.assertEqual(stream.feed("then continue. "), ["Read the price $ 42, then continue."])

    def test_numeric_clauses_and_currency_remain_contiguous(self):
        stream = SoftGuard()
        self.assertEqual(stream.feed("I picked May 5, "), [])
        self.assertEqual(stream.feed("2028. "), ["I picked May 5, 2028."])
        stream = SoftGuard(first_max_words=4)
        self.assertEqual(stream.feed("Price is now $ "), [])
        self.assertEqual(stream.feed("24 "), [])
        self.assertEqual(stream.feed("after "), ["Price is now $ 24"])
        self.assertEqual(stream.flush(), ["after"])

    def test_open_quote_hold_has_a_bound_and_flush(self):
        stream = SoftGuard()
        self.assertEqual(stream.feed('Please say "stop, '), [])
        self.assertEqual(stream.feed("here now at once "), ['Please say "stop,'])
        self.assertEqual(stream.flush(), ["here now at once"])
        stream = SoftGuard()
        self.assertEqual(stream.feed("The date was Jan. 25, "), ["The date was Jan."])
        self.assertEqual(stream.flush(), ["25,"])
        stream = SoftGuard()
        self.assertEqual(stream.feed("The date was January 25, "), [])
        self.assertEqual(stream.preview(), None)
        self.assertEqual(stream.flush(), ["The date was January 25,"])

    def test_required_edges_survive_every_partition(self):
        for text in ("Call H. L. today.", 'We chose "May." Now go.', "Pay 58. 9 people left.",
                     "None? Go. Please stop.", "Call the Dr. Now, please.", "It is 2.5 kg. Right?"):
            words = text.split()
            expected = forced(text)
            self.assertTrue(expected)
            for choices in itertools.product((False, True), repeat=len(words) - 1):
                groups = [words[0]]
                for split, word in zip(choices, words[1:], strict=True):
                    if split:
                        groups.append(word)
                    else:
                        groups[-1] += " " + word
                path = outputs([(g, i) for i, g in enumerate(groups)], text, False)
                self.assertTrue(expected.issubset(path.edges))
                self.assertFalse(path.changed_words)

    def test_punctuation_only_sides_are_not_a_proven_lexical_floor(self):
        self.assertEqual(forced("Go. ! Leave."), set())
        self.assertEqual(forced("Please go. Stop."), {10})

    def test_replay_cancellation_and_rendered_text(self):
        for mode in CHUNKS:
            for phrase in ('I chose "home, then work" today.', "We pay $ 30 at noon.", "Come on May 5, 2027."):
                case = Case("x", "x", phrase)
                result = observe(SoftGuard, case, Schedule.steps(chunks(phrase, mode)), 4)
                self.assertFalse(result.violations)
                self.assertFalse(result.cap_delay)
                self.assertFalse(calls(phrase, result).changed_words)


class FreshValidationTest(unittest.TestCase):
    def test_overlapping_document_and_sentence_ids_are_rejected(self):
        a = "# newdoc id = first\n# sent_id = unique"
        b = "# newdoc id = second\n# sent_id = other"
        self.assertEqual(validate_disjoint(a, b), {"newdoc_id": 1, "sent_id": 1})
        with self.assertRaises(ValueError):
            validate_disjoint(a, b.replace("second", "first"))
        with self.assertRaises(ValueError):
            validate_disjoint(a, b.replace("other", "unique"))

    def test_hash_mismatch_fails_before_ingestion(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "en_gum-ud-dev.conllu"
            path.write_text("not the expected corpus")
            with self.assertRaises(ValueError):
                development_source(path.parent, "gum")

    def test_adjacency_and_head_relations(self):
        rows = (
            "1\tEva\t_\tPROPN\t_\t_\t2\tflat:name\n"
            "2\tMills\t_\tPROPN\t_\t_\t3\tnsubj\n"
            "3\twalked\t_\tVERB\t_\t_\t0\troot\n"
            "4\t5\t_\tNUM\t_\t_\t5\tnummod\n"
            "5\tkm\t_\tNOUN\t_\t_\t3\tobl"
        )
        text = "Eva Mills walked 5 km"
        self.assertEqual(lexical_gaps(rows, text), {3, 18})
        self.assertEqual(lexical_gaps(rows.replace("5\tnummod", "2\tnummod"), text), {3})
        self.assertIsNone(lexical_gaps(rows, text + "."))

    def test_no_gap_inside_a_surface_form(self):
        rows = (
            "1-2\tcan't\t_\t_\t_\t_\t_\t_\n"
            "1\tca\t_\tAUX\t_\t_\t2\tfixed\n"
            "2\tn't\t_\tPART\t_\t_\t0\troot\n"
            "3\tgo\t_\tVERB\t_\t_\t2\tfixed"
        )
        self.assertEqual(lexical_gaps(rows, "can't go"), {5})
