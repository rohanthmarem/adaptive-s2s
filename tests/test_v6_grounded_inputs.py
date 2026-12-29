import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import v6_grounded_data as data
from scripts import v6_grounded_inputs as inputs
from scripts.v6_reversal_inputs import render


def encode(text):
    return SimpleNamespace(ids=list(map(ord, text)), offsets=[(i, i + 1) for i in range(len(text))])


class Prompt(unittest.TestCase):
    def setUp(self):
        self.message = data.blind()[0]

    def test_pack_uses_only_the_two_user_turns(self):
        for msg in data.blind()[:12]:
            row = inputs.encode_row(msg, encode)
            for k, pos in (("prior", 1), ("current", 3)):
                span = row["ids"][row[k]]
                self.assertEqual("".join(map(chr, span)), msg[pos][1])
            self.assertEqual("".join(map(chr, row["ids"])), render(msg))
            self.assertTrue(not np.any(row["current"] & row["prior"]))
            self.assertEqual(set(row), {"ids", "cue", "prior", "current"})

    def test_private_interventions(self):
        codes = {}
        for msg in data.blind():
            observed, words = inputs.delivery(msg)
            codes[observed] = words
            self.assertNotIn("[", words)
            table = inputs.interventions(msg)
            self.assertEqual(set(table), {"original", "no_rule", "swapped", "no_cue"})
            self.assertEqual(table["no_cue"][-1], ("user", words))
            self.assertEqual(table["no_rule"][1][1], msg[1][1].split(". ", 1)[0] + ".")
            self.assertEqual(table["no_rule"][-1], msg[-1])
            alt, rest = inputs.delivery(table["swapped"])
            self.assertEqual((alt, rest), (1 - observed if observed < 2 else 2, words))
            self.assertEqual(inputs.interventions(table["swapped"])["swapped"], msg)
        self.assertEqual(set(codes), {0, 1, 2})

    def test_bad_cue_and_empty_turn(self):
        for line in (
            "",
            "[Private delivery: funny]\nHello",
            "[Private delivery: sad]\n[Private delivery: sad]\nA",
            "Hello\n[Private delivery: sad]",
        ):
            with self.assertRaises(ValueError):
                inputs.delivery(self.message[:-1] + (("user", line),))

    def test_span_integrity(self):
        def broken(text):
            out = encode(text)
            i = text.index(self.message[1][1])
            out.offsets[i] = (i - 1, i + 1)
            return out

        with self.assertRaises(ValueError):
            inputs.encode_row(self.message, broken)

    def test_pack_does_not_expose_dev_targets_or_silently_truncate(self):
        with self.assertRaises(ValueError):
            inputs.pack([self.message], encode, 192)
        with patch.object(data, "dev_key", side_effect=AssertionError):
            block = inputs.pack([self.message], encode, 1024)
        self.assertEqual(set(block), {"ids", "prior", "current", "cue"})
        self.assertEqual(block["ids"].shape, (1, 1024))
        self.assertEqual(block["ids"].dtype, np.int64)
        self.assertEqual(block["current"].dtype, bool)
        self.assertTrue((block["ids"][0, len(render(self.message)) :] == -1).all())
        self.assertFalse(block["prior"][block["ids"] < 0].any())

    def test_shuffling_flips_whole_rules_only(self):
        examples = data.train()
        targets = inputs.labels(examples)
        flips = set()
        saved = set()
        self.assertEqual(targets["target"].dtype, np.bool_)
        for item, y, r in zip(examples, targets["target"], targets["shuffled"], strict=True):
            self.assertEqual(item.key.permission, y)
            if item.key.mode == "override":
                self.assertEqual(y, r)
            else:
                (flips if y != r else saved).add(item.key.block)
        self.assertEqual((len(flips), len(saved), len(flips & saved)), (192, 192, 0))
        self.assertEqual(targets["shuffled"].sum(), 2048)
