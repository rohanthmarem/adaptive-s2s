import hashlib
import io
import json
import unittest
from unittest.mock import patch

import numpy as np

from inkling_duplex.first_sentence import FirstSentence, Proposal
from inkling_duplex.tone_reply import ToneReplies
from scripts import v6_first_sentence as study


STOP, OTHER = study.STOPS
ATTENTION_JOB = "95745f20da32487683e621aaece0aa69"
READOUT_JOB = "50d9d16be9774eb49e1cac81d23a466f"


class Vocabulary:
    all_special_ids = (STOP, OTHER, 999)
    pieces = {
        1: "Time",
        2: " to go.",
        3: " Bring",
        4: " the map.",
        5: " Wait!",
        6: " <think>",
        7: "\ufffd",
        8: "\n",
        9: "Dr.",
        10: " Smith",
        11: " meant 1.5",
        12: " minutes,",
        13: " tomorrow.",
        14: " !!!",
    }

    def __init__(self):
        self.seen = []

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        if skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError("Changed decoder settings")
        self.seen.append(tuple(ids))
        if ids and ids[-1] == 99:
            return "New plan. Bring the map."
        if ids and ids[-1] == 98:
            return "New plan."
        return "".join(self.pieces.get(i, " item") for i in ids)


def row(*values):
    result = np.full(study.CAP, -1, dtype=np.int64)
    result[:len(values)] = values
    return result


def agent(vocab):
    return ToneReplies(None, None, None, None, vocab, study.STOPS, None, control="text")


def capture(panel):
    archive = io.BytesIO()
    np.savez(archive, generated=panel, token_logp=np.zeros(1))
    raw = archive.getvalue()
    outputs = {"context.npz": hashlib.sha256(raw).hexdigest()}
    worker = {"study": "tone_attention", "job": ATTENTION_JOB, "outputs": outputs}
    receipt = json.dumps({"job": ATTENTION_JOB, "worker": worker}).encode()
    return receipt, raw


class FirstSentenceTests(unittest.TestCase):
    def test_lexical_lookahead_without_future_access(self):
        vocab = Vocabulary()
        detector = FirstSentence(vocab)
        for i in (1, 2, 8):
            self.assertIsNone(detector.observe(i))
        self.assertEqual(detector.observe(3), Proposal("Time to go.", 4))
        self.assertEqual(vocab.seen, [(1,), (1, 2), (1, 2, 8), (1, 2, 8, 3)])
        self.assertIsNone(detector.observe(4))
        self.assertIsNone(detector.observe(5))
        self.assertEqual(len(vocab.seen), 4)

    def test_native_calls_keep_whitespace_quotes_and_pauses(self):
        text = '  “Wait!”   !!!  Use  map 1.5.\nThen go.  '
        self.assertEqual(study._verify_calls(text), ("“Wait!”", "Use  map 1.5.", "Then go."))
        self.assertEqual(study._verify_calls("... !!!"), ())

    def test_changed_native_call_order_is_an_error(self):
        with patch.object(study, "native_sentences", return_value=("Two.", "One.")):
            with self.assertRaisesRegex(ValueError, "boundaries"):
                study._verify_calls("One. Two.")

    def test_declines_abbreviations_decimals_clauses_and_partial_unicode(self):
        for ids in ((9, 10), (1, 11, 12, 3), (1, 2, 7, 3), (1, 2, 14), (1, 2, 6, 3)):
            with self.subTest(ids=ids):
                detector = FirstSentence(Vocabulary())
                self.assertFalse(any(detector.observe(i) for i in ids))

    def test_special_or_repeated_prefix_cannot_restart(self):
        for prefix in ((STOP,), (OTHER,), (999,), (248070,), (1, 1, 1, 1)):
            with self.subTest(prefix=prefix):
                detector = FirstSentence(Vocabulary())
                self.assertFalse(any(detector.observe(i) for i in (*prefix, 1, 2, 3)))

    def test_new_turn_has_no_memory_of_cancelled_turn(self):
        vocab = Vocabulary()
        detector = FirstSentence(vocab)
        detector.observe(1)
        detector.observe(2)
        detector.cancel()
        detector.cancel()
        self.assertIsNone(detector.observe(3))
        self.assertIsNone(FirstSentence(vocab).observe(3))

    def test_no_offer_after_terminal_budget(self):
        vocab = Vocabulary()
        detector = FirstSentence(vocab)
        for i in range(1000, 1000 + study.CAP - 2):
            self.assertIsNone(detector.observe(i))
        self.assertIsNone(detector.observe(2))
        self.assertIsNone(detector.observe(3))
        self.assertEqual(len(vocab.seen), study.CAP - 1)

    def test_both_stops_including_final_slot(self):
        for stop in study.STOPS:
            result = study._trial(row(1, 2, 3, *range(1000, 1188), stop), agent(Vocabulary()))
            self.assertEqual(result.consumed, study.CAP)
            self.assertEqual(result.disposition, "matched")

    def test_revision_rechecks_exact_head_and_tail(self):
        for ending, expected in ((99, "changed_head"), (98, "no_native_pair")):
            result = study._trial(row(1, 2, 3, ending, STOP), agent(Vocabulary()))
            self.assertEqual(result.proposal, Proposal("Time to go.", 3))
            self.assertEqual(result.disposition, expected)

    def test_invalid_late_output_never_reaches_native_speech(self):
        for ending in (6, 7, 999, 248070):
            result = study._trial(row(1, 2, 3, ending, STOP), agent(Vocabulary()))
            self.assertEqual(result.disposition, "blocked")
            self.assertEqual(result.sentences, ())

    def test_repeated_trigram_in_later_text_disqualifies_reuse(self):
        result = study._trial(row(1, 2, 3, 4, 3, 4, 3, STOP), agent(Vocabulary()))
        self.assertEqual(result.repeats, 1)
        self.assertFalse(result.target)
        self.assertEqual(result.disposition, "repeated_trigram")

    def test_cuts_before_after_proposal_and_immediately_before_commit(self):
        for cut in range(6):
            with self.subTest(cut=cut):
                result = study._trial(row(1, 2, 3, 4, STOP), agent(Vocabulary()), cut)
                self.assertEqual(result.status, "cancelled")
                self.assertEqual(result.sentences, ())
                self.assertEqual(result.proposal is not None, cut >= 3)
                self.assertEqual(result.consumed, cut)

    def test_full_denominator_and_no_text_in_aggregates(self):
        panel = np.array([[
            row(1, 2, 3, 4, STOP),
            row(1, 2, 3, OTHER),
            row(9, 10, 13, STOP),
            row(1, 2, 3, *range(1000, 1189)),
        ]])
        report = study._screen(panel, Vocabulary())
        self.assertEqual((report["natural_stops"], report["capped"]), (3, 1))
        self.assertEqual((report["native_multi"], report["eligible_retrospective"]), (3, 3))
        self.assertEqual((report["predicted"], report["matched"], report["usable"]), (3, 2, 1))
        self.assertEqual((report["false_positives"], report["false_negatives"]), (1, 1))
        self.assertEqual(report["would_discard"], {"incomplete": 1})
        self.assertEqual(report["remaining_content_ids"]["matched"]["zero"], 1)
        self.assertEqual(report["cancel_after_ids"]["16"], {"still_running": 1, "would_discard": 1})
        self.assertFalse(report["meets_share"])
        self.assertNotIn("Time", json.dumps(report, allow_nan=False))

    def test_no_positive_predictions(self):
        report = study._screen(np.tile(row(1, 2, STOP), (1, 4, 1)), Vocabulary())
        self.assertEqual(report["predicted"], 0)
        self.assertIsNone(report["remaining_content_ids"]["matched"]["p95"])
        self.assertFalse(report["meets_share"])

    def test_rejects_bad_geometry_padding_range_and_type(self):
        panel = np.tile(row(1, STOP), (1, 4, 1))
        for malformed in (
            panel[:, :3], panel[:, :, :-1], np.ma.array(panel), panel.astype(np.int32),
            *(np.tile(bad, (1, 4, 1)) for bad in (
                row(), row(1, 2), row(1, STOP, OTHER), row(1, -1, STOP),
                row(-2, STOP), row(248320, STOP),
            )),
        ):
            with self.assertRaises(ValueError):
                study._screen(malformed, Vocabulary())

    def test_altered_receipt_or_archive_and_incomplete_panel_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "receipt"):
            study.screen_p40(b"{}", b"", Vocabulary())
        receipt, raw = capture(np.tile(row(1, STOP), (72, 4, 1)))
        with patch.object(study, "P40", hashlib.sha256(receipt).hexdigest()):
            with self.assertRaisesRegex(ValueError, "archive"):
                study.screen_p40(receipt, raw + b"x", Vocabulary())
            with self.assertRaisesRegex(ValueError, "situation"):
                study.screen_p40(receipt, raw, Vocabulary())

    def test_p36_readout_and_mixed_worker_provenance_are_rejected_before_loading(self):
        self.assertEqual(
            study.P40, "7dc00d782882620853199f15d19320d6fee810882e92213f37481d64f63d6011"
        )
        self.assertEqual(study.P40_JOB, ATTENTION_JOB)
        receipt, raw = capture(np.tile(row(1, STOP), (1, 4, 1)))
        worker = json.loads(receipt)["worker"]
        for record in (
            {"job": READOUT_JOB, "training_receipt": {"outputs": worker["outputs"]}},
            {"job": READOUT_JOB, "worker": worker},
            {"job": ATTENTION_JOB, "worker": {**worker, "job": READOUT_JOB}},
            {"job": ATTENTION_JOB, "worker": {**worker, "study": "tone_readout"}},
        ):
            forged = json.dumps(record).encode()
            with patch.object(study, "P40", hashlib.sha256(forged).hexdigest()):
                with self.assertRaisesRegex(ValueError, "attention job"):
                    study.screen_p40(forged, raw, Vocabulary())

    def test_all_quartets_and_frozen_aggregates_are_mandatory(self):
        class Generated(Vocabulary):
            def decode(self, ids, **kwargs):
                return f"Plan {ids[0]} today. We continue."

        rows = np.arange(1000, 1000 + 292 * 192, dtype=np.int64).reshape(292, 192)
        rows[:12, :] = 1000
        rows[12, :110] = 1001
        for i in range(28, 292):
            stop_at = 96 if i < 157 else 95
            rows[i, stop_at] = STOP
            rows[i, stop_at + 1:] = -1
        panel = rows.reshape(73, 4, 192)
        receipt, raw = capture(panel)
        with patch.object(study, "P40", hashlib.sha256(receipt).hexdigest()):
            report = study.screen_p40(receipt, raw, Generated())
        self.assertTrue(report["meets_share"])
        self.assertEqual((report["version"], report["job"]), (2, ATTENTION_JOB))
        self.assertEqual((report["source"], report["arm"]), ("tone_attention", "context"))
        self.assertEqual((report["natural_stops"], report["capped"]), (264, 28))
        self.assertEqual((report["trigrams"], report["repeated_trigrams"]), (30001, 2375))
        self.assertEqual((report["replies"], report["matched"], report["usable"]), (292, 264, 264))
        self.assertEqual(report["native_calls_checked"], 528)
        self.assertEqual(report["would_discard"], {"incomplete": 28})
        self.assertEqual(report["usable_situations"], 66)
        rows[0, 0] = 1002
        receipt, raw = capture(panel)
        with patch.object(study, "P40", hashlib.sha256(receipt).hexdigest()):
            with self.assertRaisesRegex(ValueError, "validation report"):
                study.screen_p40(receipt, raw, Generated())
