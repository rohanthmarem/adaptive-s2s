import random
import unittest

from inkling_duplex.phrases import PhraseSplitter as Baseline, speakable
from scripts.utterance_boundary.candidate import EXTENSION, PhraseSplitter, sentences
from scripts.utterance_boundary.controls import EndOnly, OneLater
from scripts.utterance_boundary.development import CASES
from scripts.utterance_boundary.replay import CHUNKS, GAP, Case, Schedule, chunks, observe
from scripts.utterance_boundary.sources import label


def stream(splitter, pieces):
    out = []
    for piece in pieces:
        out.extend(splitter.feed(piece))
        splitter.preview()
    return out + splitter.flush()


class SplitTests(unittest.TestCase):
    def test_initials_remain_together_under_realistic_piece_edges(self):
        pieces = ["Let's", " ask", " J", ".", " R", ".", " A", ".", " Smith", " first", ".", " Then", " leave", "."]
        self.assertEqual(stream(Baseline(), pieces)[0], "Let's ask J.")
        self.assertEqual(stream(PhraseSplitter(), pieces), ["Let's ask J. R. A. Smith first.", "Then leave."])

    def test_ambiguous_prefix_is_never_previewed(self):
        values = ("Sure,", "Go", "Call Dr.", "Ask M.", "Pay 3.", "You owe $1,", "Around 10:",
                  "Speak to Prof.", "Meet at 3 p.m.", "In the U.S.", 'He said "take care.', "Use No.")
        for prefix in values:
            with self.subTest(prefix=prefix):
                split = PhraseSplitter()
                self.assertEqual(split.feed(prefix), [])
                self.assertIsNone(split.preview())
                self.assertEqual(split.feed(" "), [])
                self.assertEqual(split.flush(), [speakable(prefix)])
                self.assertEqual(split.flush(), [])

    def test_decimal_waits_for_digit_or_real_continuation(self):
        split = PhraseSplitter()
        self.assertEqual(split.feed("The price is £1,"), [])
        self.assertEqual(split.feed(" "), [])
        self.assertEqual(split.feed("25 today."), [])
        self.assertEqual(split.preview(), "The price is £1, 25 today.")
        self.assertEqual(split.feed(" Next"), ["The price is £1, 25 today."])
        self.assertEqual(split.flush(), ["Next"])
        split = PhraseSplitter()
        self.assertEqual(split.feed("I owe $10. "), [])
        self.assertEqual(split.feed("N"), ["I owe $10."])
        self.assertEqual(split.feed("ext is 10: 30 this evening."), [])
        self.assertEqual(split.flush(), ["Next is 10: 30 this evening."])

    def test_opening_clause_remains_early_with_markup(self):
        split = PhraseSplitter()
        self.assertEqual(split.feed("**That’s fine**,"), [])
        self.assertEqual(split.preview(), "That's fine,")
        self.assertEqual(split.preview(), "That's fine,")
        self.assertEqual(split.feed(" go ahead,"), ["That's fine,"])
        self.assertIsNone(split.preview())
        self.assertEqual(split.feed(" please!"), [])
        self.assertEqual(split.preview(), "go ahead, please!")
        self.assertEqual(split.feed(" Next"), ["go ahead, please!"])
        self.assertEqual(split.flush(), ["Next"])

    def test_nested_quotes_are_closed_before_preview_and_commit(self):
        for a, b in (('"', '"'), ("“", "”"), ("‘", "’"), ("(", ")")):
            split = PhraseSplitter()
            self.assertEqual(split.feed(f"He said {a}Don't stop. Keep going!"), [])
            self.assertIsNone(split.preview())
            self.assertEqual(split.feed(b), [])
            phrase = speakable(f"He said {a}Don't stop. Keep going!{b}")
            self.assertEqual(split.preview(), phrase)
            self.assertEqual(split.feed(" Next"), [phrase])
            self.assertEqual(split.flush(), ["Next"])

    def test_preserves_first_cap_on_ordinary_text_and_minimum_sentences(self):
        caps = PhraseSplitter(first_max_words=4)
        self.assertEqual(caps.feed("A good place to start the next project. Second plan."),
                         ["A good place to", "start the next project."])
        self.assertEqual(caps.flush(), ["Second plan."])
        self.assertEqual(PhraseSplitter(first_max_words=4).feed("Sure, "), [])
        self.assertEqual(PhraseSplitter(first_max_words=4).feed("Yes, sure. Let me "), ["Yes, sure."])
        self.assertEqual(PhraseSplitter().feed("Good question. Think about "), ["Good question."])
        self.assertEqual(PhraseSplitter(first_min_words=1, min_words=1).feed("Sure. Fine! "), ["Sure.", "Fine!"])

    def test_first_cap_can_move_earlier_to_avoid_unsafe_final_word(self):
        for atom in ("Dr. Price", "Jan. 5, 2026", "A. C. Hu", "£ 4.50", "3.2 kg", "2:30 p.m.", "July 3"):
            with self.subTest(atom=atom):
                value = f"I can check {atom} today. Anything else?"
                output = stream(PhraseSplitter(first_max_words=4), value)
                self.assertEqual(output[0], "I can check")
                self.assertIn(atom, output[1])
                self.assertEqual(" ".join(output), value)

    def test_no_legal_backoff_extends_until_safe_but_is_bounded(self):
        s = PhraseSplitter(first_max_words=2)
        self.assertEqual(s.feed("Ask Dr. "), [])
        self.assertEqual(s.feed("Jones to help"), ["Ask Dr. Jones"])
        for first in ("“open", "M."):
            words = [first] + ["W."] * (2 + EXTENSION - 1)
            bad = PhraseSplitter(first_max_words=2)
            self.assertEqual(bad.feed(" ".join(words)), [])
            self.assertIsNone(bad.preview())
            self.assertEqual(bad.feed(" "), [speakable(" ".join(words))])

    def test_every_two_piece_split_confirms_same_text_and_boundaries(self):
        for values in CASES.values():
            for tagged in values:
                case = Case.annotated("x", "two_piece", tagged)
                for cap in (0, 4):
                    expected = stream(PhraseSplitter(first_max_words=cap), [case.text])
                    for i in range(len(case.text) + 1):
                        got = stream(PhraseSplitter(first_max_words=cap), (case.text[:i], case.text[i:]))
                        self.assertEqual(got, expected, (case.key, i, cap))
                        self.assertEqual(" ".join(got), speakable(case.text))

    def test_protected_intervals_and_deadlines(self):
        for family, rows in CASES.items():
            for i, tagged in enumerate(rows):
                case = Case.annotated(f"{family}.{i}", family, tagged)
                for mode in CHUNKS:
                    schedule = Schedule.steps(chunks(case.text, mode))
                    for cap in (0, 4):
                        run = observe(PhraseSplitter, case, schedule, cap)
                        self.assertFalse(run.unsafe or run.violations or run.cap_delay, (case.key, mode, cap))
                        self.assertTrue(run.early, (case.key, mode, cap))
                        if not cap:
                            self.assertEqual(run.timely, len(case.deadlines), case.key)

    def test_progress_and_reconstruction_on_irregular_input(self):
        rng = random.Random(3392323)
        words = ["Ok,", "Wait.", "One", "A.", "Dr.", "North", "7", "12.", "19:", "04", "3.4", "3.50,",
                 "2nd,", "next", "£", "USD", "Mar.", "Apr", "Friday,", "yes!", "Thousand", "p.m.", "kg.",
                 '"Now', 'go."', '"okay."', "right,”", "(ask", "us)", "to", "again", "...", "…", "—", "*",
                 "-", "/", ":", "“Ready", "?", "1990.", "12kg", "##", "**Ok.**"]
        for i in range(600):
            cap = rng.randrange(8)
            text = "".join(rng.choice(words) + rng.choice([" ", "  ", "\u00a0", "\t"])
                           for _ in range(rng.randrange(2, 18)))
            case = Case(str(i), "progress", text)
            runs = [observe(PhraseSplitter, case, Schedule.steps(chunks(text, m)), cap) for m in CHUNKS]
            self.assertEqual(len({r.cuts for r in runs}), 1)
            self.assertFalse(any(r.violations or r.cap_delay for r in runs))


class ClockTests(unittest.TestCase):
    def test_downstream_boundary_can_reintroduce_the_initial_split(self):
        row = Case.annotated("sample", "initials", "Please tell [Dr. L. W. Brown] now.| Then wait.")
        run = observe(PhraseSplitter, row, Schedule.steps(chunks(row.text, "pieces")))
        self.assertFalse(run.unsafe)
        self.assertEqual(run.legacy.calls, 5)
        self.assertEqual(len(run.legacy.unsafe), 3)
        self.assertEqual(run.shared.calls, 2)
        self.assertFalse(run.shared.unsafe or run.shared.token_loss or run.shared.changed)

    def test_backend_preserves_real_sentences_and_original_text(self):
        parts = ["It costs 3.50 today.", 'Visit example.org and click "Next."', "Any questions?"]
        self.assertEqual(list(sentences(" ".join(parts), GAP)), parts)
        parts = ["Hello.", "Ask  Dr. Lee about $ 5. 40 today.", '“Ready? Go!”', "Goodbye."]
        self.assertEqual(list(sentences("   ".join(parts), GAP)), parts)

    def test_render_time_requires_the_exact_preview_to_survive(self):
        row = Case("a", "example", "I agree. We can go.")
        schedule = Schedule(("I agree", ".", " We", " can", " go", "."), (40., 59., 80., 90., 95., 105.), 115.)
        self.assertEqual((r := observe(PhraseSplitter, row, schedule)).render, 59.)
        self.assertEqual((r.first, r.reused), (80., 2))
        self.assertEqual(observe(OneLater, row, schedule).first, 90.)
        self.assertEqual(observe(EndOnly, row, schedule).first, 115.)
        row = Case("b", "example", "Open docs.txt right away.")
        schedule = Schedule.steps(["Open docs.", "txt", " right", " away."])
        r = observe(PhraseSplitter, row, schedule)
        self.assertEqual((r.render, r.first, r.previewed, r.reused), (4, 5, 2, 1))

    def test_timing_and_text_corruption_must_be_visible(self):
        with self.assertRaises(ValueError):
            Schedule(("ok",), (1.,), .5).check("ok")
        with self.assertRaises(ValueError):
            Schedule(("no",), (1.,), 2.).check("yes")
        with self.assertRaises(ValueError):
            Schedule(("a", "b"), (1.,), 2.).check("ab")

    def test_word_position_annotations_match_rendered_coordinates(self):
        case = Case("x", "test", " **Please**  call Dr.  Good now.   Then wait.")
        record = label(case, "3-4 !5")
        self.assertTrue(record.protected(len("Please call Dr.")))
        self.assertFalse(record.protected(len("Please call Dr. Good")))
        self.assertFalse(record.protected(len("Please call")))
        index, due = record.deadlines[0]
        self.assertEqual(index, len("Please call Dr. Good now."))
        self.assertEqual(case.text[due - 2:due], ". ")
        with self.assertRaises(ValueError):
            label(case, "3-4 !3")
        with self.assertRaises(ValueError):
            label(case, "8")

    def test_empty_and_markup_fragments_reconstruct_speakable_form(self):
        for pieces in (("", "  ", "**"), ("", "**Fine**,", "  okay."), ("We", "  have  ", "##", " it.")):
            case = Case("c", "empty", "".join(pieces))
            self.assertFalse(observe(PhraseSplitter, case, Schedule.steps(pieces)).violations)


if __name__ == "__main__":
    unittest.main()
