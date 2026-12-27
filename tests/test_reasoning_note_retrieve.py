import itertools
import json
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from reasoning_note_retrieve import (
    BASIC,
    MIXES,
    Corpus,
    NoteIndex,
    Utterance,
    header,
    uniform,
)


def count(text):
    return len(text.encode())


def examples():
    return (
        Utterance("We left the pipe out of the estimate.", "Taylor"),
        Utterance("The red pipe is not ready.", "Sam"),
        Utterance("Yesterday the pipe was ready.", "Sam"),
        Utterance("I can pick up the other items.", "Taylor"),
        Utterance("Shall we check the weather again?", "Taylor"),
        Utterance("No.", "Sam"),
        Utterance("We voted to cancel the meeting.", "Taylor"),
    )


class RetrieverContract(unittest.TestCase):
    def test_budget_order_and_identity(self):
        rows = examples()
        index = NoteIndex(rows, token_count=count)
        q = "What did Sam say about the red pipe?"
        for method in (*BASIC, *MIXES):
            for budget in [0, 70, 180, 310, 900]:
                with self.subTest(method=method, budget=budget):
                    ex = index.select(q, method=method, budget=budget)
                    self.assertEqual(ex.tokens, count(ex.content))
                    self.assertLessEqual(ex.tokens, budget)
                    self.assertEqual(ex.ids, tuple(sorted(set(ex.ids))))
                    if ex.status == "retrieved":
                        self.assertEqual(ex.sources, tuple(rows[i] for i in ex.ids))
                        self.assertEqual(
                            [json.loads(line) for line in ex.content.splitlines()[2:]],
                            [[i, rows[i].speaker, rows[i].text] for i in ex.ids],
                        )
                    else:
                        self.assertEqual(ex.content, "")

    def test_exact_negation_preserved_for_high_overlap(self):
        rows = examples()
        q = "What did Sam say about the red pipe?"
        idx = NoteIndex(rows, token_count=count)
        budget = count(header(q, timed=False)) + idx.costs[1]
        for method in ("keyword", "bm25", "joint"):
            ex = idx.select(q, method=method, budget=budget)
            self.assertEqual(ex.ids, (1,))
            self.assertIn("not ready", ex.content)

    def test_no_owner_or_generated_text_in_anonymous_result(self):
        note = NoteIndex(examples(), token_count=count, anonymous=True)
        pack = note.select("What happened?", budget=4096)
        self.assertNotIn("Taylor", pack.content)
        self.assertEqual({u.speaker for u in pack.sources}, {None})

    def test_gate_and_empty_states(self):
        idx = NoteIndex(examples(), token_count=count)
        q = "Are the hedgehogs hibernating?"
        self.assertEqual(idx.select(q, threshold=0.1).status, "weak_overlap")
        self.assertEqual(idx.select(q, budget=1).status, "question_too_long")
        self.assertEqual(
            idx.select(q, budget=count(header(q, timed=False))).status, "no_unit_fits"
        )
        self.assertEqual(
            NoteIndex([], token_count=count).select(q).status, "no_observations"
        )
        with self.assertRaises(ValueError):
            idx.select(q, method="not_supported")
        with self.assertRaises(ValueError):
            idx.select(q, budget=-1)

    def test_uniform_partition_and_latest(self):
        for n in range(20):
            self.assertEqual(sorted(uniform(n)), list(range(n)))
        idx = NoteIndex(examples(), token_count=count)
        q = "What did they decide?"
        remaining = idx.costs[-1] + idx.costs[-2]
        self.assertEqual(
            idx.select(
                q, budget=count(header(q, timed=False)) + remaining, method="latest"
            ).ids,
            (5, 6),
        )

    def test_recent_contiguous_does_not_fill_from_before_overlong_sentence(self):
        idx = NoteIndex(
            [Utterance("A"), Utterance("Z" * 350), Utterance("C")], token_count=count
        )
        self.assertEqual(
            idx.select("Any update?", budget=160, method="latest").ids, (2,)
        )

    def test_reject_cost_that_cannot_be_added(self):
        idx = NoteIndex(examples(), token_count=lambda s: count(s) + 1)
        with self.assertRaisesRegex(ValueError, "Nonadditive"):
            idx.select("What happened?", budget=4096)

    def test_timed_note_chronology(self):
        obj = {
            "text": "Please don't. Please stay.",
            "audio_ms": 1200,
            "words": [
                {"text": t, "start": i / 5, "end": (i + 1) / 5}
                for i, t in enumerate(["Please", "don't.", "Please", "stay."])
            ],
        }
        idx = NoteIndex.from_note(obj, token_count=count)
        ex = idx.select("What do I do now?")
        self.assertEqual(ex.ids, (0, 1))
        self.assertEqual(
            json.loads(ex.content.splitlines()[-1]), [1, 400, 800, None, "Please stay."]
        )
        self.assertEqual(
            NoteIndex.from_note(obj, token_count=count, as_of_ms=1100)
            .select("Anything?")
            .status,
            "no_observations",
        )

    def test_deterministic_under_query_permutations(self):
        rows = examples()
        costs = [1] * len(rows)
        questions = ("Whose pipe?", "How was the weather?", "Was it canceled?")
        index = Corpus(rows)
        ref = {}
        for perm in itertools.permutations(questions):
            for q in perm:
                picked = index.query(q).pack("spread", costs, 2)
                self.assertEqual(ref.setdefault(q, picked), picked)

    def test_sliding_baseline_deduplicates_and_respects_the_cap(self):
        rows = examples()
        query = Corpus(rows).query("Can we use the red pipe? What about the weather?")
        rng = random.Random(807)
        for _ in range(40):
            c = [rng.randrange(1, 6) for _ in rows]
            for method in ("passage", "spread", "bm25"):
                ids = query.pack(method, c, 12)
                free = 12 - sum(c[i] for i in ids)
                self.assertGreaterEqual(free, 0)
                self.assertEqual(list(ids), sorted(set(ids)))
                self.assertTrue(
                    all(cost > free for i, cost in enumerate(c) if i not in ids)
                )

    def test_repeated_evidence_is_not_deduplicated_by_text(self):
        rows = (Utterance("Please wait."),) * 4
        for method in (*BASIC, *MIXES):
            self.assertEqual(
                Corpus(rows).query("Wait?").pack(method, (1,) * 4, 4), tuple(range(4))
            )
