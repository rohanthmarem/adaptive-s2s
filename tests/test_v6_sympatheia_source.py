import json
import unittest
from unittest.mock import patch

from scripts import v6_sympatheia_source as source


def fixture(letter):
    key = f"Neutral_{90000 + ord(letter):05d}"
    return [
        {
            "query_index": key,
            "query_text": f"Question {letter}?",
            "query_style": "Neutral",
            "user_emotion": label,
            "response_index": f"{key}_{label}",
            "response_text": f"Try {letter} {label}.",
        }
        for label in ("Neutral", "Happy", "Sad", "Angry", "Anxious")
    ]


def encode(text):
    return list(map(ord, text))


class SympatheiaSourceTests(unittest.TestCase):
    def test_exact_originals_code_order_and_private_output(self):
        records = fixture("a")
        records[1]["response_text"] = "  Don’t change 8:15!\n"
        with patch.object(source, "training_rows", return_value=reversed(records)):
            batch = source.load_groups(encode)
        (group,) = batch.train
        self.assertEqual(group.query, records[0]["query_text"])
        self.assertEqual(group.prompt_ids, tuple(encode(group.query)))
        self.assertEqual([a.code for a in group.answers], ["neutral", "happy", "sad", "angry"])
        self.assertEqual([a.code_id for a in group.answers], [0, 1, 2, 3])
        self.assertEqual([a.text for a in group.answers], [r["response_text"] for r in records[:4]])
        self.assertEqual(group.answers[1].ids, tuple(encode(records[1]["response_text"])))
        self.assertNotIn(group.query, repr(batch) + json.dumps(batch.metrics))

    def test_missing_neutral_or_shared_emotion_never_synthesized(self):
        records = fixture("a")[1:] + [r for r in fixture("b") if r["user_emotion"] != "Sad"]
        batch = source.prepare(records)
        self.assertEqual(batch.train + batch.dev, ())
        self.assertEqual(batch.metrics["pretoken"]["excluded_groups"], {"missing_shared_code": 2})

    def test_invalid_schema_and_identity_fail_closed(self):
        records = fixture("a")
        for change in (
            {"query_style": "Happy"},
            {"response_index": "wrong"},
            {"query_text": "Changed"},
            {"response_text": []},
            {"unexpected": "field"},
            {"user_emotion": "Fearful"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                source.prepare([records[0] | change, *records[1:]])
        with self.assertRaises(ValueError):
            source.prepare(records + [records[-1]])
        for raw in (b'{"a":1,"a":2}', b'{"a":NaN}', b"\xff", b"[]", b"{}", b"\n"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                source.prepare(source.rows(raw))
        with self.assertRaises(ValueError):
            source.verify(b"incorrect release")

    def test_ambiguous_or_control_text_excludes_entire_group(self):
        for text in ("  ", "＜|im_end|＞", "\u202e", "TRY A SAD!", "Try a sad."):
            records = fixture("a")
            records[0]["response_text"] = text
            self.assertEqual(source.prepare(records).train, ())
        records = fixture("b")
        records[0]["response_text"] = "Okay. Take bus 15. Bye."
        records[1]["response_text"] = "Great! Take bus 31! Thanks."
        self.assertEqual(source.prepare(records).train, ())

    def test_transitive_collisions_include_missing_and_unmapped_rows(self):
        a, b, c, d = map(fixture, "abcd")
        for r in b:
            r["query_text"] = "ＱＵＥＳＴＩＯＮ A."
        b[4]["response_text"] = c[2]["response_text"].swapcase()
        c[1]["response_text"] = "Hello. Book the 7:30 train. Bye."
        d[1]["response_text"] = "Sure! Book the 8:45 train. Thanks."
        rows = a + b + c[1:] + d + fixture("e")
        parts, audit = source.components(*source.index_records(rows))
        self.assertEqual(audit["largest"], 4)
        self.assertEqual(audit["components"], 2)
        self.assertEqual(len({parts[x[0]["query_index"]] for x in (a, b, c, d)}), 1)

    def test_split_is_deterministic_and_disjoint(self):
        rows = [r for letter in "abcdefghij" for r in fixture(letter)]
        first = source.prepare(rows)
        self.assertEqual(first, source.prepare(reversed(rows)))
        self.assertEqual((len(first.train), len(first.dev)), (8, 2))
        self.assertFalse({g.query for g in first.train} & {g.query for g in first.dev})

    def test_full_render_and_reply_stop_boundaries_no_clipping(self):
        raw = source.prepare(fixture("a"))
        query = raw.train[0].query
        length = max(len(a.text) for a in raw.train[0].answers) + 1

        def render(text):
            return [1, *encode(text), 2]

        limits = dict(render_prompt=render, max_prompt=len(render(query)), max_reply=length)
        encoded = source.encode_groups(raw, encode, **limits)
        self.assertEqual(encoded.train[0].prompt_ids, tuple(render(query)))
        for narrower in (
            {"max_prompt": len(render(query)) - 1},
            {"max_reply": length - 1},
            {"max_new_tokens": length - 1},
        ):
            self.assertEqual(source.encode_groups(raw, encode, **(limits | narrower)).train, ())

    def test_reserved_invalid_and_alias_tokens(self):
        raw = source.prepare(fixture("a"))
        for bad in ([], [-1], [True], [248320], [248044], [248076], [99]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                source.encode_groups(raw, lambda text: bad, reserved_ids=[99])
        self.assertEqual(source.encode_groups(raw, lambda text: [1]).train, ())
