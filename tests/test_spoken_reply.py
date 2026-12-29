import unittest

from inkling_duplex.spoken_reply import SpokenReply


def stream(text, width=1):
    turn = SpokenReply()
    parts = []
    for end in range(width, len(text) + 1, width):
        parts.extend(turn.feed(text[:end]))
    return parts + turn.feed(text, "stop")


class SpokenReplyTests(unittest.TestCase):
    def test_first_successor_releases_once(self):
        reply = SpokenReply()
        for snapshot in ("", "Thanks", "Thanks.", "Thanks. ", "Thanks. \ufffd"):
            self.assertEqual(reply.feed(snapshot), [])
        self.assertEqual(reply.feed("Thanks. W"), ["Thanks."])
        self.assertEqual(reply.feed("Thanks. W"), [])
        self.assertEqual(reply.feed("Thanks. What's next? I"), ["What's next?"])
        self.assertEqual(reply.feed("Thanks. What's next? I can help", "stop"), ["I can help"])
        self.assertTrue(reply.closed)
        self.assertFalse(reply.incomplete)
        self.assertEqual(reply.feed("Thanks. What's next? I can help", "stop"), [])

    def test_multiple_decisions_and_natural_stop_in_one_snapshot(self):
        text = "  I’m here. \t What happened?!\n\nTake  your time!   "
        expected = ["I’m here.", "What happened?!", "Take your time!"]
        self.assertEqual(SpokenReply().feed(text, "stop"), expected)
        self.assertEqual(stream("Just a moment"), ["Just a moment"])

    def test_titles_initials_and_abbreviations(self):
        for sentence in (
            "Dr. R. J. Patel met Prof. Drew at St. Jude.",
            "We saw the U.S. Army.",
            "Try e.g. figs or pears.",
            "We could try fruit e.g., figs or pears.",
            "Ask Ms. Jones about Dept. No. 42.",
            "The train leaves at 7 p.m. sharp.",
            "Try the 7 a.m. train.",
            "The trip ends at 7 p.m.",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(stream(sentence + " Next stop."), [sentence, "Next stop."])

    def test_numbers_dates_times_and_decimal_prefixes(self):
        for sentence in (
            "Pay $1,234.50 on Jan. 12.",
            "Try 1.5, 2.5, or 3.5 ml.",
            "Take 2.5 mg at 9:30 a.m. with 1,200 ml.",
            "The result is 3.14159.",
            "Room No. 6 is open.",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(stream(sentence + " Then wait."), [sentence, "Then wait."])
        self.assertEqual(SpokenReply().feed("Your total comes to $42."), [])

    def test_list_markers_stay_with_their_items(self):
        text = "First: 1. Open the box.\r\n2. Set it down.\n3) Go ahead."
        self.assertEqual(stream(text), ["First: 1. Open the box.", "2. Set it down.", "3) Go ahead."])
        text = "1.\nCall Bill\n2)\tSend a note\n3. Check in"
        self.assertEqual(stream(text), ["1. Call Bill", "2) Send a note", "3. Check in"])
        self.assertEqual(stream("- Take a breath\n- Try again"), ["- Take a breath", "- Try again"])

    def test_mention_email_url_and_version(self):
        for sentence in (
            "Ask @sam.jones or a.b+alias@example.org.",
            "Visit https://example.com:8080/v1.2?q=ok&x=42.",
            "Use www.example.com/help.",
            "Look at version 1.2.3.",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(stream(sentence + " Then retry."), [sentence, "Then retry."])

    def test_quoted_speech_and_enclosures(self):
        for sentence in (
            "She whispered, “You’re okay. Don’t worry.”",
            "He asked “Do you agree?” quietly.",
            "She said ‘That’s fine. I’ll wait.’",
            'I said "Stay here. Wait for me."',
            "We can wait (maybe a day, maybe two).",
            "I thought... maybe later.",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(stream(sentence + " Then we left."), [sentence, "Then we left."])

    def test_soft_pauses_require_enough_words(self):
        for phrase in (
            "If you have a second,",
            "First fill the jar:",
            "Leave the door open;",
            "Wait until they arrive —",
        ):
            with self.subTest(phrase=phrase):
                reply = SpokenReply()
                self.assertEqual(reply.feed(phrase), [])
                self.assertEqual(reply.feed(phrase + " t"), [phrase])
                self.assertEqual(reply.feed(phrase + " then tell me.", "stop"), ["then tell me."])
        self.assertEqual(stream("Yes, I can help."), ["Yes, I can help."])
        linked = "I know what you mean by that, but wait."
        self.assertEqual(stream(linked), [linked])

    def test_long_clause_with_dangling_word_and_amount(self):
        prefix = "one two three four five six seven eight nine ten eleven twelve thirteen"
        for group in ("fourteen", "the train", "$25 million", "Dr. Hart", "not ready"):
            with self.subTest(group=group):
                phrase = prefix + " " + group
                self.assertEqual(stream(phrase + " then stop."), [phrase, "then stop."])

    def test_hard_deadline_preserves_enclosure_state_and_whole_words(self):
        head = "“" + " ".join(["still"] * 18)
        reply = SpokenReply()
        self.assertEqual(reply.feed(head + " "), [])
        self.assertEqual(reply.feed(head + " waiting. More"), [head])
        self.assertEqual(reply.feed(head + " waiting. More words.” Next"), ["waiting. More words.”"])
        self.assertEqual(reply.feed(head + " waiting. More words.” Next", "stop"), ["Next"])
        self.assertEqual(stream(" ".join(["and"] * 19)), [" ".join(["and"] * 18), "and"])

    def test_whitespace_fold_is_only_rendering_change(self):
        text = " \t‘Don’t   stop!’\n\n **Take_this**  now.\r\n2. 🐦 It’s José’s #1 pick;  2 < 3. "
        for width in (1, 2, 5, 13, 1000):
            with self.subTest(width=width):
                parts = stream(text, width)
                self.assertEqual(" ".join(parts), " ".join(text.split()))
                self.assertTrue(all(part and part == part.strip() for part in parts))

    def test_every_utf8_byte_boundary(self):
        text = "I’m glad you’re here. José said “Take care.” 🫶 Let’s talk."
        raw = text.encode()
        reply = SpokenReply()
        parts = []
        for i in range(len(raw) + 1):
            pieces = reply.feed(raw[:i].decode(errors="replace"))
            self.assertNotIn("\ufffd", "".join(pieces))
            parts.extend(pieces)
        parts.extend(reply.feed(text, "stop"))
        self.assertEqual(" ".join(parts), text)
        self.assertFalse(reply.incomplete)

    def test_repair_replaces_only_pending_text(self):
        reply = SpokenReply()
        self.assertEqual(reply.feed("That works. Fi\ufffd. More words."), ["That works."])
        self.assertEqual(reply.feed("That works. Go"), [])
        self.assertEqual(reply.feed("That works. Good to go.", "stop"), ["Good to go."])

    def test_revised_prefix_or_joined_word_fails_closed(self):
        for changed in ("It works. Next", "That works", "That works.com", "That works! Next", ""):
            with self.subTest(changed=changed):
                reply = SpokenReply()
                self.assertEqual(reply.feed("That works. Next"), ["That works."])
                with self.assertRaisesRegex(ValueError, "revised"):
                    reply.feed(changed)
                self.assertTrue(reply.closed)
                self.assertEqual(reply.feed("That works. Next", "stop"), [])

    def test_cancel_discards_pending_text_and_all_late_callbacks(self):
        reply = SpokenReply()
        self.assertEqual(reply.feed("Stay here. I"), ["Stay here."])
        reply.cancel()
        reply.cancel()
        self.assertTrue(reply.cancelled)
        self.assertTrue(reply.closed)
        self.assertEqual(reply.feed("Stay here. I'm back."), [])
        self.assertEqual(reply.feed("Stay here. I'm back.", "stop"), [])
        self.assertEqual(reply.tail, "")
        self.assertEqual(SpokenReply().feed("New turn.", "stop"), ["New turn."])

    def test_cap_keeps_stable_sentences_and_marks_exact_tail(self):
        for tail in (
            "Almost don", "Call Dr.", "Time is 3.", "Price $12.5", "Call @sam.",
            "See https://docs.example.", "One more thing…", "He said “OK.", "1.", "A \ufffd later.",
            "If you have a second, please che",
        ):
            with self.subTest(tail=tail):
                reply = SpokenReply()
                parts = reply.feed("All right. Let's go! " + tail, "length")
                self.assertEqual(parts, ["All right.", "Let's go!"])
                self.assertTrue(reply.closed)
                self.assertTrue(reply.incomplete)
                self.assertEqual(reply.tail, tail)
                self.assertEqual(reply.feed("A later fix.", "stop"), [])

    def test_cap_is_not_a_natural_stop(self):
        for text in ("almost done ", "not yet", "No whitespace at all"):
            with self.subTest(text=text):
                reply = SpokenReply()
                self.assertEqual(reply.feed(text, "length"), [])
                self.assertEqual(reply.tail, text.strip())
                self.assertEqual(stream(text), [text.strip()])
        reply = SpokenReply()
        self.assertEqual(reply.feed("Hold on. A"), ["Hold on."])
        self.assertEqual(reply.feed("Hold on. All set!", "length"), ["All set!"])
        self.assertFalse(reply.incomplete)

    def test_cap_ignores_unstable_bytes_and_later_punctuation(self):
        reply = SpokenReply()
        self.assertEqual(reply.feed("Wait.\ufffd More.", "length"), [])
        self.assertEqual(reply.tail, "Wait.\ufffd More.")
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            SpokenReply().feed("broken\ufffd", "stop")

    def test_cap_at_every_character_accounts_for_every_word(self):
        sentences = ["Start now.", "Finish soon!", "Ready yet?"]
        text = " ".join(sentences)
        for end in range(len(text) + 1):
            with self.subTest(end=end):
                reply = SpokenReply()
                snapshot = text[:end]
                parts = reply.feed(snapshot, "length")
                self.assertEqual(parts, sentences[:len(parts)])
                self.assertEqual(len(parts), sum(mark in snapshot for mark in ".!?"))
                self.assertEqual(" ".join([*parts, reply.tail]).strip(), snapshot.strip())

    def test_cap_accepts_complete_lines_but_not_unfinished_clauses(self):
        reply = SpokenReply()
        self.assertEqual(reply.feed("Try again\nIf you still need help,\n", "length"), ["Try again"])
        self.assertEqual(reply.tail, "If you still need help,")

    def test_nonwords_do_not_start_a_voice_request(self):
        for text in ("", " \t\n ", "!!! ...", "—", "🫶"):
            with self.subTest(text=text):
                self.assertEqual(stream(text), [])

    def test_special_markup_and_controls_are_rejected_even_across_snapshots(self):
        for marker in (
            "<|im_start|>", "|>", "<think>", "</think>", "__PHASE6_AUDIO_SLOT__",
            '<break time="5s"/>', "[[aI]]", "[here](/aI/)", "\x00", "\x1b", "\u202e", "\ud800",
        ):
            with self.subTest(marker=marker):
                reply = SpokenReply()
                text = "Please " + marker + " now."
                sent = []
                with self.assertRaisesRegex(ValueError, "Unsafe"):
                    for i in range(len(text) + 1):
                        sent.extend(reply.feed(text[:i]))
                self.assertEqual(sent, [])
                self.assertTrue(reply.closed)

    def test_invalid_api_input_closes_turn(self):
        for snapshot, reason in ((b"not decoded", None), (None, "stop"), ("Hello", "finish")):
            with self.subTest(snapshot=snapshot, reason=reason):
                reply = SpokenReply()
                with self.assertRaises(ValueError):
                    reply.feed(snapshot, reason)
                self.assertTrue(reply.closed)
