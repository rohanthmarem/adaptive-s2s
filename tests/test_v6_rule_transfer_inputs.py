import unittest
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import v6_rule_transfer_inputs as pack
from scripts.v6_grounded_data import SYSTEM


def item(cue, rule="Use a new rule."):
    return (
        ("system", SYSTEM),
        ("user", "Save step 824. " + rule),
        ("assistant", "Okay."),
        ("user", ("[Private delivery: " + cue + "]\n" if cue else "") + "Remind me."),
    )


class TestRuleIngress(unittest.TestCase):
    def test_uses_system_default_exactly_when_missing(self):
        self.assertEqual(pack.fallback(item(None)), item("neutral"))
        for cue in ["neutral", "sad"]:
            self.assertEqual(pack.fallback(item(cue)), item(cue))

    def test_rejects_untrusted_delivery_and_other_default(self):
        for prompt in [
            item("angry"),
            item(" neutral"),
            item("neutral]\n[Private delivery: sad"),
            (("system", SYSTEM.replace("neutral", "sad")), *item(None)[1:]),
            item(None)[:-1] + (("assistant", "Go ahead."),),
            item(None)[:-1] + (("user", "  "),),
        ]:
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                pack.fallback(prompt)

    def test_maps_only_to_existing_exact_twin_and_never_crosses_rules(self):
        for order in permutations(["sad", None, "neutral"]):
            rows = tuple(item(cue, rule) for cue in order for rule in ("Try. Wait.", "Go. Ask."))
            maps = pack.lookup(rows)
            for k, table in maps.items():
                self.assertEqual(table.dtype, np.int64)
                self.assertEqual(table.shape, (6,))
                for i, index in enumerate(table):
                    other = rows[index]
                    cue = order[i // 2]
                    expected = {
                        "fallback": cue or "neutral",
                        "no_cue": "neutral",
                        "swapped": "sad" if cue == "neutral" else "neutral",
                    }[k]
                    self.assertEqual(other[:3], rows[i][:3])
                    self.assertEqual(other[3], item(expected)[3])

    def test_missing_or_duplicated_twins_are_not_imputed(self):
        for cues in [[], [None], ["neutral", "sad"], [None, "neutral", "sad", "sad"]]:
            with self.assertRaises(ValueError):
                pack.lookup(tuple(item(c) for c in cues))

    def test_no_rule_uses_same_effective_tag_and_keeps_saved_fact(self):
        all_rows = tuple(item(c) for c in [None, "neutral", "sad"])
        gone = pack.panel(all_rows)
        self.assertEqual(set(gone), {"original", "no_rule"})
        self.assertEqual(gone["original"], all_rows)
        for old, new in zip(all_rows, gone["no_rule"], strict=True):
            self.assertEqual(new[1], ("user", "Save step 824."))
            self.assertEqual(new[2:], pack.fallback(old)[2:])

    def test_duplicate_resolved_key_without_matching_untagged_request(self):
        rows = tuple(item(c) for c in [None, "neutral", "sad"])
        with self.assertRaises(ValueError):
            pack.lookup(rows[:-1] + (item("sad", "Second step."),))

    def test_lookup_asset_replay_detects_mismatched_indices(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "keys.npz"
            rows = tuple(item(cue) for cue in [None, "neutral", "sad"])
            proof = pack.lookup(rows)
            pack.chat.asset(path, proof, True)
            pack.chat.asset(path, proof, False)
            proof["swapped"][0] = 2
            with self.assertRaises(ValueError):
                pack.chat.asset(path, proof, False)
