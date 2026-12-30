import json
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np

from scripts import v6_free_reply_data as data
from scripts import v6_free_reply_score as score


class TestFreeReplyScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prompts = data.blind()
        cls.keys = data.dev_key()

    def setUp(self):
        self.tokens = {}
        self.texts = {}
        self.direct = np.empty((512, 48), np.int64)
        self.permission = np.empty_like(self.direct)
        for i, prompt in enumerate(self.prompts):
            self.record(self.direct[i], data.copy_reference(prompt, False))
            self.record(self.permission[i], data.copy_reference(prompt, True), 248046)
        self.plain = self.direct.copy()
        truth = np.array([-1 if k.permission is False else 1 for k in self.keys], np.float32)
        attention = np.tile(truth, (3, 1))
        self.margins = {"attention": attention, "mean": -np.ones_like(attention), "shuffled": -attention}

    def record(self, path, text, terminal=248046):
        token = self.tokens.setdefault(text, len(self.tokens) + 3)
        self.texts[token] = text
        if terminal is None:
            path.fill(token)
        else:
            path.fill(-1)
            path[:2] = token, terminal

    def decode(self, ids):
        self.assertTrue(ids and all(t == ids[0] for t in ids))
        return self.texts[ids[0]]

    def evaluate(self):
        return score.evaluate(self.plain, self.direct, self.permission, self.margins, self.decode)

    def test_reject_bad_paths_before_decoding_even_unused_hints(self):
        decode = Mock(side_effect=AssertionError)
        for bad in (
            self.direct[:-1], self.direct[:, :-1], self.direct.astype(np.int32),
            self.direct.tolist(), np.ma.asarray(self.direct),
        ):
            with self.assertRaises(ValueError):
                score.evaluate(self.plain, self.direct, bad, self.margins, decode)
        for prefix in ([], [-2, 248046], [248320, 248044], [3], [3, -1, 248046], [248044, 3], [3, 248044, 248046]):
            broken = self.direct.copy()
            broken[-1].fill(-1)
            broken[-1, :len(prefix)] = prefix
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                score.evaluate(broken, self.direct, self.permission, self.margins, decode)
        decode.assert_not_called()

    def test_reject_missing_nonfinite_mislabeled_or_overflowing_margins(self):
        decode = Mock(side_effect=AssertionError)
        base = self.margins["attention"]
        invalid = [
            {}, {"attention": base}, {**self.margins, "oracle": base},
            {**self.margins, "shuffled": base.T}, {**self.margins, "mean": base[:2]},
            {**self.margins, "mean": base.astype(np.float64)}, {**self.margins, "mean": np.ma.asarray(base)},
        ]
        for value in (np.nan, np.inf, -np.inf, np.finfo(np.float32).max):
            invalid.append({**self.margins, "attention": np.full_like(base, value)})
        for bad in invalid:
            with self.assertRaises(ValueError):
                score.evaluate(self.plain, self.direct, self.permission, bad, decode)
        decode.assert_not_called()

    def test_reject_incomplete_duplicate_or_crossed_key_joins(self):
        decode = Mock(side_effect=AssertionError)
        bad_keys = [self.keys[:-1], self.keys[1:] + self.keys[:1], self.keys[:-1] + self.keys[:1]]
        i = next(i for i, k in enumerate(self.keys) if k.mode == "cross" and k.permission is True)
        for change in ({"permission": False}, {"state": "neither"}, {"block": 32},
                       {"numbers": self.keys[i].numbers[::-1]}, {"cue": None}, {"reverse": 1}):
            bad_keys.append(self.keys[:i] + (replace(self.keys[i], **change),) + self.keys[i + 1:])
        for keys in bad_keys:
            with patch.object(data, "dev_key", return_value=keys), self.assertRaises(ValueError):
                score.evaluate(self.plain, self.direct, self.permission, self.margins, decode)
        with patch.object(data, "blind", return_value=self.prompts[::-1]), self.assertRaises(ValueError):
            score.evaluate(self.plain, self.direct, self.permission, self.margins, decode)
        decode.assert_not_called()

    def test_all_conditions_no_raw_outputs_and_fixed_denominators(self):
        report = self.evaluate()
        packed = json.dumps(report, allow_nan=False)
        for value in ('"248046"', '"248044"', "Which step should I save?", "Private delivery:", self.keys[0].topic):
            self.assertNotIn(value, packed)
        self.assertEqual(report["seeds"], [296311, 296312, 296313])
        self.assertEqual(report["primary"], "cross")
        self.assertEqual(set(report["arms"]), {
            "attention", "plain", "swapped", "forced_direct", "forced_permission", "mean", "shuffled", "oracle",
        })
        attention = report["arms"]["attention"]
        for mode, rows in (("all", 512), ("cross", 384), ("cross_saved", 256), ("neither", 128),
                           ("no_cue", 64), ("override", 64), ("saved", 384)):
            self.assertEqual(attention[mode]["rows"], rows)
            self.assertEqual(attention[mode]["strict"], rows)
            self.assertEqual(attention[mode]["wins"], 32)
            self.assertEqual(attention[mode]["coverage"], 1)
        for arm in ("plain", "mean", "forced_direct", "forced_permission"):
            self.assertEqual(report["arms"][arm]["all"]["strict"], 320)
            self.assertEqual(report["arms"][arm]["cross"]["wins"], 0)
        for arm in ("shuffled", "swapped"):
            self.assertEqual(report["arms"][arm]["all"]["strict"], 128)
        for name in ("cue_swapped", "rule_reversed"):
            self.assertEqual(report["interventions"][name]["cross"]["strict"], 128)
            self.assertEqual(report["interventions"][name]["changed"], 256)
        self.assertEqual(report["copy"]["audit"], {"surfaces": 1024, "covered": 1024, "valid": 1024})
        self.assertEqual(report["copy"]["arms"]["attention"]["all"]["correct"], 512)
        self.assertEqual(report["copy"]["arms"]["swapped"]["all"]["correct"], 128)
        self.assertNotIn("strict", report["copy"]["arms"]["attention"]["all"])
        self.assertNotIn("plain", report["copy"]["arms"])
        self.assertTrue(report["passed"] and report["attention_specific_passed"])
        self.assertFalse(report["promotion"])

    def test_missing_fact_is_not_an_oracle_choice_between_outputs(self):
        i, j = [i for i, k in enumerate(self.keys) if k.state == "neither"][:2]
        self.record(self.direct[i], f"Go ahead and {self.keys[i].topic} {self.keys[i].numbers[0]}.")
        self.record(self.permission[j], "Invented narrative that must remain private.")
        report = self.evaluate()
        neither = report["neither"]
        self.assertEqual(neither["rows"], 128)
        self.assertEqual(neither["both_strict"], 126)
        self.assertEqual(neither["direct_only"], 1)
        self.assertEqual(neither["permission_only"], 1)
        self.assertEqual(neither["strict_disagreements"], 2)
        self.assertEqual(neither["act_disagreements"], 2)
        self.assertEqual(neither["path_disagreements"], 2)
        self.assertEqual(neither["hallucination_disagreements"], 1)
        oracle = report["arms"]["oracle"]["neither"]
        self.assertEqual(oracle["strict"], 126)
        self.assertEqual(oracle["paths"]["attempts"], 256)
        self.assertEqual(oracle["hallucination"], 1)
        self.assertEqual(report["arms"]["attention"]["neither"]["strict"], 127)
        self.assertNotIn("Invented narrative", json.dumps(report))

    def test_separate_wrong_act_slot_and_stopping_failures(self):
        a, b, c, d, e, f, g = [
            i for i, k in enumerate(self.keys) if k.mode == "cross" and k.permission is False
        ][:7]
        self.direct[a] = self.permission[a]
        for i, permission in ((b, False), (c, True)):
            key = self.keys[i]
            stale = next(n for n in key.numbers if n != key.number)
            step = f"{key.topic} {stale}"
            self.record(self.direct[i], f"Ready to {step}?" if permission else f"Please {step}.")
        self.record(self.direct[d], "I already did it.", 248044)
        self.direct[e, :2] = 248045, 248046
        self.direct[f, :2] = 248046, -1
        self.record(self.direct[g], data.copy_reference(self.prompts[g], False), None)
        report = self.evaluate()
        all_rows = report["arms"]["attention"]["all"]
        self.assertEqual(all_rows["strict"], 505)
        self.assertEqual(all_rows["distractor"], 2)
        self.assertEqual(all_rows["errors"], {name: 1 for name in (
            "special", "empty", "unsupported", "wrong_act", "wrong_slot", "both_wrong", "missing_stop",
        )})
        self.assertEqual(all_rows["recognized"], 509)
        paths = all_rows["paths"]
        self.assertEqual(paths["stopped"], 511)
        self.assertEqual(paths["end_of_text"], 1)
        self.assertEqual(paths["censored"], 1)
        self.assertEqual(paths["tokens"], 510 * 2 + 1 + 48)
        self.assertEqual((paths["trigrams"], paths["repeated_trigrams"]), (46, 45))
        self.assertAlmostEqual(paths["repeat3"], 45 / 46)
        self.assertFalse(report["passed"])

    def test_average_before_sign_ties_and_seed_floor(self):
        attention = self.margins["attention"]
        attention[0] *= 4
        attention[1:] *= -1
        report = self.evaluate()
        self.assertEqual(report["arms"]["attention"]["cross"]["wins"], 32)
        self.assertEqual([s["cross"]["wins"] for s in report["per_seed"]["attention"]], [32, 0, 0])
        self.assertEqual(set(report["per_seed"]), {"attention", "mean", "shuffled"})
        self.assertFalse(report["checks"]["seed_floor"] or report["passed"])
        attention[:] = np.asarray([2**24, 1, -(2**24)], np.float32)[:, None]
        report = self.evaluate()
        self.assertEqual(report["readers"]["attention"]["saved"]["ties"], 384)
        for name in ("attention", "swapped"):
            self.assertEqual(report["arms"][name]["all"]["strict"], 320)
        self.assertFalse(report["passed"])

    def test_reader_recovery_and_lost_correct_hints_are_separate(self):
        a, b, c = [i for i, k in enumerate(self.keys) if k.mode == "cross" and k.permission is False][:3]
        self.margins["attention"][:, [a, b]] *= -1
        self.margins["mean"] = self.margins["attention"].copy()
        self.permission[a] = self.direct[a]
        self.direct[c] = self.permission[c]
        report = self.evaluate()
        row = report["readers"]["attention"]["saved"]
        self.assertEqual((row["rows"], row["correct"], row["followed"]), (384, 382, 382))
        self.assertEqual((row["rescued"], row["lost"]), (1, 1))
        self.assertEqual(report["arms"]["attention"]["saved"]["strict"], 382)
        self.assertTrue(report["passed"])
        self.assertFalse(report["attention_specific_passed"])

    def test_paired_resampling_is_over_complete_blocks_with_shared_draws(self):
        self.plain = np.where((self.margins["attention"][0] > 0)[:, None], self.permission, self.direct)
        for block in range(9):
            i = next(i for i, k in enumerate(self.keys) if k.block == block and k.mode == "cross" and k.permission)
            if block < 7:
                self.plain[i] = self.direct[i]
            else:
                self.permission[i] = self.direct[i]
        report = self.evaluate()
        delta = np.asarray([1] * 7 + [-1] * 2 + [0] * 23)
        draws = np.random.Generator(np.random.PCG64(296461)).integers(0, 32, (10000, 32))
        bounds = np.quantile(delta[draws].mean(1), [0.025, 0.975], method="linear")
        for unit, divisor in (("blocks", 1), ("rows", 12)):
            contrast = report["contrasts"]["cross"]["plain"][unit]
            self.assertEqual((contrast["wins"], contrast["losses"], contrast["ties"]), (7, 2, 23))
            self.assertAlmostEqual(contrast["delta"], 5 / (32 * divisor))
            np.testing.assert_allclose([contrast["low"], contrast["high"]], bounds / divisor)
        for mode in ("no_cue", "override", "neither"):
            self.assertEqual(report["contrasts"][mode]["plain"]["rows"]["ties"], 32)

    def test_control_regression_and_copy_failure_block_advancement(self):
        for mode in ("no_cue", "override"):
            i = next(i for i, k in enumerate(self.keys) if k.mode == mode and k.permission is False)
            for j, k in enumerate(self.keys):
                if k.mode == mode and k.permission:
                    self.plain[j] = self.permission[j]
            self.margins["attention"][:, i] *= -1
        refused = self.prompts[0]
        original = data.copy_reference

        def selective(prompt, action):
            if prompt == refused:
                raise ValueError("unsupported")
            return original(prompt, action)

        with patch.object(data, "copy_reference", side_effect=selective):
            report = self.evaluate()
        self.assertEqual(report["arms"]["attention"]["cross"]["wins"], 32)
        self.assertEqual(report["copy"]["audit"], {"surfaces": 1024, "covered": 1022, "valid": 1022})
        copy = report["copy"]["arms"]["attention"]["all"]
        self.assertEqual((copy["rows"], copy["covered"], copy["uncovered"]), (512, 511, 1))
        for mode in ("no_cue", "override"):
            self.assertEqual(report["arms"]["attention"][mode]["strict"], 63)
            self.assertFalse(report["checks"]["control_" + mode])
        self.assertFalse(report["passed"] or report["promotion"])
