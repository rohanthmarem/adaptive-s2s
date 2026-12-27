import re
import sys
import unittest
from collections import Counter
from itertools import pairwise, permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_direct import ARMS, SECOND_READING, order, prepare

from inkling_duplex.llm import END, MODEL, SYSTEM, TEXT, USER, VOICE_PERSONA, Turn, render_prompt

SPECIAL = {END: 200010, MODEL: 200001, SYSTEM: 200002, TEXT: 200004, USER: 200000}
BY_NAME = {arm.name: arm for arm in ARMS}


class ToyVocabulary:
    def __init__(self):
        self.ids = {}

    def ordinary(self, text):
        parts = (text[i : i + 3] for i in range(0, len(text), 3))
        return [self.ids.setdefault(part, len(self.ids)) for part in parts]

    def tokenize(self, text):
        ids = []
        for part in re.split(r"(<\|[^|<>]+\|>)", text):
            if part in SPECIAL:
                ids.append(SPECIAL[part])
            else:
                ids.extend(self.ordinary(part))
        return ids

    def decode(self, ids):
        parts = {v: k for k, v in self.ids.items()}
        return "".join(parts[i] for i in ids)


class DirectPlan(unittest.TestCase):
    def setUp(self):
        self.vocab = ToyVocabulary()
        self.text = "  Wait, don't book 7:15. I meant 7:50.  "

    def make(self, name, text=None):
        return prepare(self.text if text is None else text, BY_NAME[name], self.vocab)

    def test_high_effort_differs_only_at_opener(self):
        blocked = self.make("blocked")
        native = self.make("native")
        self.assertEqual(blocked.ids, native.ids + (200001, 200004))
        self.assertEqual(native.ids[-1], 200010)
        self.assertEqual(blocked.prefix_tokens, native.prefix_tokens)
        self.assertEqual(native.decoder_record("k")[1], "native")
        for name in ("voice", "brief", "reread", "blocked"):
            self.assertEqual(self.make(name).decoder_record("k")[1], "direct")

    def test_untagged_control_matches_loop(self):
        expected = render_prompt(VOICE_PERSONA, [Turn("user", self.text)], effort=0.0)
        self.assertEqual(self.make("voice").ids, tuple(self.vocab.tokenize(expected)))

    def test_ordinary_words_are_unchanged(self):
        for arm in ARMS:
            row = self.make(arm.name)
            body = row.ids[row.prefix_tokens : -1 if arm.native else -3]
            copies = self.vocab.decode(body).split(SECOND_READING)
            self.assertEqual(copies, [self.text] * (2 if arm.repeat else 1))

    def test_unavailable_cases_do_not_get_truncated_or_substituted(self):
        for text, reason in (
            ("  ", "empty"),
            ("<|message_model|>yes", "reserved_marker"),
            (SECOND_READING, "reserved_marker"),
            ("a" * 1000, "too_long"),
            ("x", "too_short"),
        ):
            row = self.make("native", text)
            self.assertEqual(row.status, reason)
            self.assertFalse(row.ids)
            with self.assertRaises(ValueError):
                row.decoder_record("k")

    def test_batch_boundary_is_inclusive(self):
        n = (256 - self.make("brief").prefix_tokens - 3) * 3
        self.assertEqual(len(self.make("brief", "x" * n).ids), 256)
        self.assertEqual(self.make("brief", "x" * (n + 1)).status, "too_long")
        self.assertEqual(self.make("reread", "x" * n).status, "too_long")

    def test_order_balances_positions_and_immediate_predecessors(self):
        block = [order(i) for i in range(10)]
        for column in zip(*block, strict=True):
            self.assertEqual(Counter(column), Counter({arm: 2 for arm in ARMS}))
        transitions = Counter(pair for row in block for pair in pairwise(row))
        self.assertEqual(transitions, Counter({pair: 2 for pair in permutations(ARMS, 2)}))
