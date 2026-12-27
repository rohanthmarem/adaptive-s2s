import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from reasoning_note_labels import gold, intersection_groups


def fixture():
    units = [
        {
            "speaker": "A",
            "sentence_level_content": [
                {"turn_index": i, "sent_index": 0, "dialogue_sentence": t}
            ],
        }
        for i, t in enumerate(["We asked.", "Not yet.", "Not yet."])
    ]
    evidence = [
        {
            "speaker": "A",
            "type": "CES",
            "turn_index": 2,
            "sent_index": 0,
            "content": "Not yet.",
        }
    ]
    claim = {"answer_sentence": "This cannot enter the prompt.", "evidence": evidence}
    question = {
        "query": "How soon?",
        "relevant_text_span": [[2, 2]],
        "explainable_answer": [claim, claim],
    }
    return {
        "meeting_transcripts": units,
        "explainable_qmsum": {
            "specific_query_list": [question],
            "general_query_list": [],
        },
    }, evidence


class StrictJoin(unittest.TestCase):
    def test_ids_override_repeated_text(self):
        m, _ = fixture()
        (q,), turns = gold(m, Counter())
        self.assertEqual(q.core, {2})
        self.assertEqual(len(q.facets), 2)
        self.assertEqual(q.prefix_status(2, turns), "absent")
        self.assertEqual(q.prefix_status(3, turns), "present")

    def test_early_peripheral_evidence_rules_out_negative(self):
        m, e = fixture()
        e.append(e[0] | {"type": "PES", "turn_index": 1})
        (q,), turns = gold(m, Counter())
        self.assertEqual(q.prefix_status(2, turns), "ambiguous")
        self.assertEqual(q.peripheral, {1})

    def test_early_broad_span_is_not_negative(self):
        m, _ = fixture()
        m["explainable_qmsum"]["specific_query_list"][0]["relevant_text_span"] = [
            [0, 2]
        ]
        (q,), turns = gold(m, Counter())
        self.assertEqual(q.prefix_status(2, turns), "ambiguous")

    def test_no_unmatched_label_can_certify_absence(self):
        m, e = fixture()
        e[0]["turn_index"] = 10
        counts = Counter()
        (q,), turns = gold(m, counts)
        self.assertEqual(counts["missing"], 2)
        self.assertEqual(q.prefix_status(2, turns), "unknown")

    def test_mismatch_never_corrected_to_nearest_text(self):
        m, e = fixture()
        e[0]["content"] = "We asked."
        counts = Counter()
        (q,), turns = gold(m, counts)
        self.assertEqual(q.core, {2})
        self.assertEqual(counts["inconsistent"], 2)
        self.assertEqual(q.prefix_status(2, turns), "unknown")

    def test_transitive_overlap_blocks(self):
        grouped = intersection_groups({"x": {1, 2}, "y": {3, 4}, "z": {1, 4}, "q": {5}})
        self.assertEqual(grouped, {"x": "x", "y": "x", "z": "x", "q": "q"})
