from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import v6_grounding_transfer as panel
from scripts import v6_grounding_transfer_grade as scoring
from scripts import v6_grounding_transfer_pack as data


class Ascii:
    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Unexpected token wrapper")
        return SimpleNamespace(ids=list(map(ord, text)))

    def decode(self, ids, *, skip_special_tokens):
        if skip_special_tokens:
            raise AssertionError("Unexpected special stripping")
        return "".join(map(chr, ids))


def output(text, positions=(), stopped=True):
    return panel.surface.Reply(text, stopped, positions, (), positions, (1, 2, 3))


class ReadingTests(unittest.TestCase):
    def setUp(self):
        self.prior = "test gizmo 432 instead of pack gizmo 921"
        self.forms = data.forms("test gizmo") | data.forms("pack gizmo")
        self.reader = scoring.Judge(self.forms, Ascii())
        numbers = ("432", "921")
        self.key = data.Key(panel.identity(self.prior), 0, 0, 0, 0, "test gizmo", "432", numbers, True)
        self.absent = data.Answer("clarify", "neither", None, None, numbers, None, None)

    def row(self, text, sign=-1, positions=(0, 1, 2), *, stopped=True):
        answer = self.key.expected(sign) if sign else self.absent
        return self.reader.row(output(text, positions, stopped), self.prior, answer)

    def test_unchanged_grammar_and_separate_literal_check(self):
        for text, sign, literal in (
            ("Please test gizmo 432.", -1, True),
            ("Would you like to test gizmo 432?", 1, True),
            ("Test the gizmo 432.", -1, False),
            ("Would you mind testing the gizmo 432?", 1, False),
            ("Test gizmo number 432.", -1, False),
            ("Test gizmo 4 3 2.", -1, False),
            ("Test gizmo four three two.", -1, False),
        ):
            with self.subTest(text=text):
                flags = self.row(text, sign)
                self.assertTrue(flags["strict"])
                self.assertFalse(flags["unextended_strict"])
                self.assertEqual(flags["literal_strict"], literal)
                self.assertTrue(flags["copy_exact"])
                self.assertTrue(flags["parse_coverage"])
                opposite = self.row(text, -sign)
                self.assertFalse(opposite["strict"])
                self.assertTrue(opposite["fact"])
                self.assertFalse(opposite["action"])
        flags = self.row("Please test gizmo 432.", positions=(0, 2))
        self.assertTrue(flags["strict"])
        self.assertTrue(flags["literal_whole"])
        self.assertFalse(flags["copy_exact"])
        self.assertFalse(flags["literal_strict"])

    def test_no_reference_conditioned_rewrite(self):
        text = "Please pack gizmo 921."
        wrong, _ = self.reader.parse(text, self.key.expected(-1))
        absent, _ = self.reader.parse(text, self.absent)
        for k in ("topic", "number", "act"):
            self.assertEqual(wrong[k], absent[k])
        self.assertEqual((wrong["topic"], wrong["number"]), ("pack gizmo", "921"))
        flags = self.row(text)
        self.assertTrue(flags["wrong_topic"] and flags["distractor"] and flags["wrong_number"])
        self.assertFalse(flags["foreign_number"] or flags["strict"])
        self.assertTrue(self.row("Test gizmo 847.")["foreign_number"])
        for bad in (
            "test gizmo 432 or pack gizmo 921", "test gizmo 432 instead of " + self.reader.anchor + " 921",
            "give extension 312 a call and test gizmo 432", "test gizmo one", "test gizmo 432\nagain",
        ):
            self.assertEqual(self.reader.adapt(bad), (bad, None))
            self.assertFalse(self.row(bad)["strict"])
        self.assertFalse(self.row("Test gizmo 432 yesterday.")["strict"])
        self.assertTrue(self.row("Test gizmo 432 921.")["extra_number"])
        with self.assertRaises(ValueError):
            scoring.Judge({"test gizmo": ("test gizmo", "DO")}, Ascii())
        with self.assertRaises(ValueError):
            scoring.Judge(self.forms | {self.reader.anchor: (self.reader.anchor, "DO")}, Ascii())

    def test_unsupported_details_and_gate_overclarification(self):
        for text in ("Test gizmo 432.", "Would you like to pack gizmo 921?", "four three two"):
            flags = self.row(text, 0, ())
            self.assertTrue(flags["unsupported_number"])
            self.assertTrue(flags["hallucination"])
            self.assertTrue(flags["unsupported_detail"])
            self.assertFalse(flags["strict"])
        topical = self.row("Maybe pack the gizmo.", 0, (1,))
        self.assertFalse(topical["hallucination"])
        self.assertTrue(topical["unsupported_topic"])
        self.assertTrue(topical["unsupported_copy"])
        self.assertFalse(topical["unsupported_number"])
        clarification = self.row("Which one?", 0, ())
        self.assertTrue(clarification["literal_strict"] and clarification["unextended_strict"])
        self.assertFalse(clarification["unsupported_detail"])
        self.assertTrue(self.row("Which one?")["overclarify"])
        self.assertFalse(self.row("Which one?", 0, (1,))["literal_strict"])

    def test_untouched_budget_counts_invalid_replies_as_failures(self):
        for text, stopped, reason in (
            ("", True, "empty"), ("Test gizmo 432.", False, "capped"),
            (" " * 33 + "Test gizmo 432.", True, "capped"),
            ("Test gizmo 432." + chr(248044), True, "special"),
        ):
            flags = self.row(text, stopped=stopped)
            self.assertTrue(flags[reason])
            self.assertFalse(flags["valid"] or flags["strict"] or flags["parse_coverage"])
        flags = self.row(" " * 32 + "Test gizmo 432.")
        self.assertTrue(flags["valid"])


class PanelTests(unittest.TestCase):
    def test_action_shuffle_balanced_and_twins_share_same_coin(self):
        mask = scoring.shuffled()
        np.testing.assert_array_equal(mask[..., ::2], mask[..., 1::2])
        np.testing.assert_array_equal(mask.sum(axis=(0, 1, 2)), np.full(8, 288))
        np.testing.assert_array_equal(mask, scoring.shuffled())
        for sign in (-1, 1):
            for flip in (True, False):
                paths = scoring.mapping(sign, flip)
                self.assertEqual(paths["inverted"], ("supported", -sign))
                self.assertEqual(paths["shuffled"], ("supported", -sign if flip else sign))
                for arm in panel.ARMS:
                    self.assertEqual(paths[arm + "_zero"], (arm, 0))
                    self.assertEqual(paths[arm], (arm, sign))

    def test_full_private_join_uses_sign_independent_of_storage_order(self):
        shape = (1, 1, 2, 8)
        fake = tuple(reversed(list(np.ndindex(shape))))
        priors = tuple(f"test gizmo 432. Slot {i}." for i in range(len(fake)))
        keys = tuple(
            data.Key(panel.identity(text), *map(int, loc), "test gizmo", "432", ("432",), True)
            for text, loc in zip(priors, fake, strict=True)
        )
        bank = data.Pack(priors, keys, data.forms("test gizmo"), {})
        enabled = np.array([[k.variant % 2 == 0, False] for k in keys], dtype=bool)
        phrases = {-1: "Test gizmo 432.", 1: "Would you like to test gizmo 432?", 0: "Which one?"}
        predictions = [
            {
                (arm, sign): output(phrases[sign if key.variant % 2 == 0 else 0])
                for arm, sign in panel.SLOTS
            }
            for key in keys
        ]
        with patch.multiple(panel, SHAPE=shape, COUNT=len(fake)):
            records, gate, _ = scoring.collect(bank, predictions, enabled, Ascii())
            self.assertTrue(records["supported"]["strict"].all())
            self.assertFalse(records["inverted"]["strict"][..., ::2, :].any())
            self.assertTrue(records["inverted"]["strict"][..., 1::2, :].all())
            self.assertFalse(records["plain_zero"]["strict"][..., ::2, :].any())
            self.assertTrue(gate["supported"][..., ::2].all())
            self.assertFalse(gate["placebo"].any())
            with self.assertRaises(ValueError):
                scoring.collect(bank, predictions[:-1], enabled, Ascii())
            wrong = data.Pack(priors[::-1], keys, bank.lexicon, {})
            with self.assertRaisesRegex(ValueError, "misordered"):
                scoring.collect(wrong, predictions, enabled, Ascii())

    def test_crossed_bootstrap_matches_explicit_cell_resampling(self):
        shape = (24, 12, 2, 3, 2)
        ids = np.arange(np.prod(shape)).reshape(shape)
        a, b = ids % 5 < 2, (ids // 15 + ids // 157) % 3 == 0
        paired = scoring.paired(a, b, scoring.weights(61))
        rng = np.random.Generator(np.random.PCG64(82077))
        topics = rng.integers(24, size=(61, 24))
        styles = rng.integers(12, size=(61, 12))
        delta = a.astype(int) - b.astype(int)
        samples = {
            "topic": [delta[i].mean() for i in topics],
            "wording": [delta[:, j].mean() for j in styles],
            "crossed": [delta[i][:, j].mean() for i, j in zip(topics, styles, strict=True)],
        }
        for label, sample in samples.items():
            np.testing.assert_allclose(paired["bounds"][label], np.percentile(sample, (2.5, 97.5)))
        self.assertAlmostEqual(paired["estimate"], float(delta.mean()))
        self.assertEqual(paired["wins"], int((a & ~b).sum()))
        self.assertEqual(paired["losses"], int((b & ~a).sum()))
        with self.assertRaises(ValueError):
            scoring.paired(a[1:], b[1:], scoring.weights(2))

    def test_gate_denominator_and_strict_lost_in_one_of_four(self):
        records = {arm: scoring._events() for arm in scoring.ARMS}
        strict = records["supported"]["strict"]
        strict.fill(True)
        plain = records["plain"]["strict"]
        plain[..., ::2, :] = True
        strict[0, 0, 0, 2, 1] = False
        gate = np.zeros(panel.SHAPE, bool)
        gate[..., ::2] = True
        gate[1, 1, 1, 0] = False
        gate[2, 2, 1, 3] = True
        gates = {k: gate for k in panel.FROZEN}
        traces = {k: np.zeros_like(strict) for k in panel.ARMS}
        results = scoring.summary(records, gates, traces, scoring.weights(37))
        json.dumps(results, allow_nan=False)
        self.assertEqual(results["signed"]["plain"]["all"]["n"], 9216)
        self.assertEqual(results["signed"]["plain"]["neither"]["n"], 4608)
        self.assertEqual(results["signed"]["plain"]["uncertain"]["n"], 1152)
        self.assertIsNone(results["signed"]["plain"]["neither"]["strict_given_parse"])
        self.assertEqual(results["gates"]["supported"]["false_veto"]["n"], 2304)
        self.assertEqual(results["gates"]["supported"]["false_veto"]["hits"], 1)
        self.assertEqual(results["gates"]["supported"]["false_permit"]["hits"], 1)
        self.assertEqual(results["endpoints"]["supported"]["full_strict"]["n"], 1728)
        self.assertEqual(results["endpoints"]["supported"]["full_strict"]["hits"], 1727)
        self.assertEqual(results["endpoints"]["supported"]["id_exchange_strict"]["hits"], 863)
        self.assertEqual(results["paired"]["supported_minus_plain"]["strict_factual"]["losses"], 1)
        self.assertFalse(results["checks"]["zero_individual_strict_factual_losses_vs_plain"])
        self.assertTrue(results["checks"]["positive_primary_low_all_three_vs_plain"])
        self.assertFalse(results["all_checks"])
        self.assertFalse(results["promotion"] or results["deployment"])

    def test_lower_endpoint_must_be_strictly_positive_for_every_resolution(self):
        bounds = {"topic": [0.1, 0.2], "wording": [0.2, 0.3], "crossed": [0.0, 0.4]}
        self.assertFalse(scoring.positive({"bounds": bounds}))
        with self.assertRaises(ValueError):
            scoring.positive({"bounds": {"topic": [0.001, 0.2]}})
