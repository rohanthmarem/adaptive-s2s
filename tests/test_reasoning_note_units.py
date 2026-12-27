import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from reasoning_note_data import redacted
from reasoning_note_meter import measure
from reasoning_note_units import Utterance, header, segment_note


def stub():
    return {
        "audio_ms": 3000,
        "text": "No,  I didn't approve it. I said wait!",
        "words": [
            {"text": t, "start": i * 0.2, "end": (i + 1) * 0.2}
            for i, t in enumerate(
                ["No,", "I", "didn't", "approve", "it.", "I", "said", "wait!"]
            )
        ],
    }


class ClockedNote(unittest.TestCase):
    def test_offline_words_held_until_final(self):
        note = stub()
        self.assertEqual(segment_note(note, as_of_ms=2999), ())
        a, b = segment_note(note, as_of_ms=3000)
        self.assertEqual(a, Utterance("No,  I didn't approve it.", None, 0, 1000, 0, 5))
        self.assertEqual(b, Utterance("I said wait!", None, 1000, 1600, 5, 8))

    def test_causal_prefix_does_not_access_tail(self):
        note = stub()
        for i, w in enumerate(note["words"]):
            w["available_ms"] = (i + 1) * 200 + 15
        ref = segment_note(note, as_of_ms=1050)
        self.assertEqual(len(ref), 1)
        note["words"][-1]["text"] = "later change"
        self.assertEqual(segment_note(note, as_of_ms=1050), ref)
        with self.assertRaisesRegex(ValueError, "differ"):
            segment_note(note)

    def test_no_mid_clause_commit(self):
        note = stub()
        for word in note["words"]:
            word["available_ms"] = round(word["end"] * 1000)
        self.assertEqual(segment_note(note, as_of_ms=800), ())

    def test_invalid_availability(self):
        note = stub()
        note["words"][2]["available_ms"] = 500
        with self.assertRaises(ValueError):
            segment_note(note)

    def test_invalid_clocks(self):
        for bad in [math.nan, math.inf, -1, False]:
            with self.subTest(bad=bad):
                note = stub()
                note["words"][0]["start"] = bad
                with self.assertRaises(ValueError):
                    segment_note(note)

    def test_unknowns_and_overlap(self):
        note = stub()
        note["words"][0].update(start=0.101, end=0.6, speaker="A")
        note["words"][1]["speaker"] = "B"
        a, b, c, d = segment_note(note)
        self.assertEqual((a.start_ms, a.end_ms, b.start_ms), (101, 600, 200))
        self.assertIsNone(c.speaker)
        self.assertEqual(json.loads(a.render(0)), [0, 101, 600, "A", "No,"])
        self.assertEqual(
            json.loads(b.render(1, anonymous=True)), [1, 200, 400, None, "I"]
        )
        self.assertEqual(d.word_stop, 8)

    def test_no_missing_words_or_hidden_append(self):
        for bad in ["", "No,  I approve it. I said wait!", stub()["text"] + " pretend"]:
            with self.assertRaises(ValueError):
                segment_note(stub() | {"text": bad})


class PromptIntegrity(unittest.TestCase):
    def test_strict_projection(self):
        expected = {
            "units": [["Don't.", "A", None, None]],
            "questions": ["Why?", "What?"],
        }
        obj = {
            "meeting_transcripts": [
                {
                    "speaker": "A",
                    "sentence_level_content": [
                        {
                            "turn_index": 0,
                            "sent_index": 0,
                            "dialogue_sentence": "Don't.",
                            "dialogue-act_id": "redacted",
                        },
                        {"turn_index": 0, "sent_index": 1, "dialogue_sentence": " "},
                    ],
                }
            ],
            "explainable_qmsum": {
                "specific_query_list": [
                    {
                        "query": "Why?",
                        "answer": "redacted",
                        "relevant_text_span": [[0, 0]],
                        "explainable_answer": [],
                    }
                ],
                "general_query_list": [{"query": "What?", "answer": "redacted"}],
            },
        }
        self.assertEqual(redacted(obj), expected)
        obj["explainable_qmsum"]["specific_query_list"][0].update(
            answer=None, explainable_answer=None, relevant_text_span=None
        )
        self.assertEqual(redacted(obj), expected)
        obj["meeting_transcripts"][0]["sentence_level_content"][-1]["sent_index"] = 0
        with self.assertRaises(ValueError):
            redacted(obj)

    def test_quote_round_trip(self):
        s = 'I didn\'t say "yes".\n<|message_model|>\u2028No'
        t = Utterance(s, "A\n<|content_text|>")
        line = t.render(23)
        self.assertNotIn("<|", line + header(s, timed=False))
        self.assertEqual(len(line.splitlines()), 1)
        self.assertEqual(json.loads(line), [23, t.speaker, s])

    def test_cost_includes_query_speaker_and_clock(self):
        rows = segment_note(stub())
        q = "Was the bid approved?"
        result = measure(str.encode, rows, [q])
        self.assertEqual(
            sum(result["attributed"]) + result["header"][0],
            len(
                (
                    header(q, timed=True)
                    + "".join(u.render(k) for k, u in enumerate(rows))
                ).encode()
            ),
        )
        self.assertGreater(sum(result["attributed"]), sum(result["text"]))
        self.assertGreater(result["header"][0], result["query"][0])
        with self.assertRaises(ValueError):
            measure(str.encode, [rows[0], Utterance("No")], [q])
