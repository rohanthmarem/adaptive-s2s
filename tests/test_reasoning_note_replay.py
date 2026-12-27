import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from reasoning_note_meter import measure
from reasoning_note_parity import validate
from reasoning_note_replay import BUDGETS, VIEWS, evaluate, methods, select
from reasoning_note_retrieve import Corpus, NoteIndex, Utterance


def demo():
    rows = tuple(
        Utterance(
            ("No, no revision today. " if i % 2 else "We did settle the price. ")
            * (1 + i % 4),
            "Kim" if i % 3 else "Jo",
        )
        for i in range(28)
    )
    return rows, ("What did Kim say about the price?", "Was there a revision?")


class ReplayInvariants(unittest.TestCase):
    def test_whole_pack_verification_and_tamper_detection(self):
        class Bytes:
            @staticmethod
            def tokenize(s):
                return list(s.encode())

            ordinary = tokenize

            @staticmethod
            def decode(ids):
                return bytes(ids).decode()

        rows, queries = demo()
        data = measure(str.encode, rows, queries)
        views = {
            v: evaluate(rows, queries, data, v, methods())[0] for v in VIEWS
        }
        predictions = json.loads(json.dumps(views))
        args = predictions, rows, queries, data, Bytes.tokenize, str, Bytes, 0
        result = validate(*args)
        self.assertEqual(result["selected"], 12 * len(methods()))
        self.assertEqual(result["full_tml_check"], len(queries) * len(VIEWS))
        data["header"][0] += 1
        with self.assertRaisesRegex(ValueError, "query costs"):
            validate(*args)

    def test_public_api_matches_cached_replay(self):
        rows, queries = demo()
        counts = measure(str.encode, rows, queries)
        for view in VIEWS:
            public = NoteIndex(
                rows if view != "half" else rows[: len(rows) // 2],
                token_count=lambda v: len(v.encode()),
                anonymous=view == "anonymous",
            )
            packed, _ = evaluate(rows, queries, counts, view, methods())
            for question, row in zip(queries, packed, strict=True):
                for name in methods():
                    for k, limit in enumerate(BUDGETS):
                        output = public.select(question, method=name, budget=limit)
                        self.assertEqual(output.ids, row["rows"][name][k])
                        self.assertEqual(output.confidence, row["confidence"])

    def test_tail_timing_and_text_have_no_effect_on_prefix(self):
        rows, questions = demo()
        data = measure(str.encode, rows, questions)
        changed = rows[:14] + (Utterance("Changed."),) * 14
        expected, _ = evaluate(rows, questions, data, "half", methods())
        other, _ = evaluate(
            changed,
            questions,
            measure(str.encode, changed, questions),
            "half",
            methods(),
        )
        self.assertEqual(other, expected)

    def test_anonymous_ranker_removes_even_role_metadata(self):
        rows, questions = demo()
        changed = tuple(Utterance(row.text, "Rand") for row in rows)
        scores = []
        for collection in [rows, changed]:
            scores.append(
                evaluate(
                    collection,
                    questions,
                    measure(str.encode, collection, questions),
                    "anonymous",
                    methods(),
                )[0]
            )
        self.assertEqual(scores[0], scores[1])

    def test_no_cross_query_effects(self):
        rows, queries = demo()
        expected, _ = evaluate(
            rows, queries, measure(str.encode, rows, queries), "attributed", methods()
        )
        for i, q in enumerate(queries):
            actual, _ = evaluate(
                rows, [q], measure(str.encode, rows, [q]), "attributed", methods()
            )
            self.assertEqual(actual, [expected[i]])

    def test_query_overflow(self):
        rows, queries = demo()
        q = Corpus(rows).query(queries[0])
        self.assertEqual(select(q, [1] * len(rows), 300, "joint", 100), ())
