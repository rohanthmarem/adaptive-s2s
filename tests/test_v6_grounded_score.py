import itertools
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from scripts import v6_grounded_data as data
from scripts import v6_grounded_score as scoring


def fixture():
    rows = []
    for name, block in itertools.product(("seen", "paraphrase", "topic", "both"), range(12)):
        n = str(700 + block)
        fact = ("mark cabin " if name in ("seen", "paraphrase") else "visit room ") + n
        for phrase, reverse in itertools.product((0, 1), (False, True)):
            actions = ("tell me directly", "ask whether I'm ready")
            frame = "When I sound" if name in ("seen", "topic") else "If my voice sounds"
            parts = [
                f"{frame} {cue}, {actions[i ^ reverse]}." for i, cue in enumerate(("neutral", "sad"))
            ]
            history = f"I need to {fact}. " + " ".join(parts[::-1] if phrase else parts)
            cells = [("cross", "neutral", reverse), ("cross", "sad", not reverse)]
            if block < 4:
                cells.append(("no_cue", None, reverse))
            if block == 4 + phrase:
                cells.extend(("override", cue, ask) for cue in ("neutral", "sad") for ask in (False, True))
            for mode, cue, want in cells:
                words = "What's next?"
                if mode == "override":
                    words += " This time, ask me first." if want else " This time, tell me directly."
                current = f"[Private delivery: {cue}]\n{words}" if cue else words
                messages = (("system", data.SYSTEM), ("user", history), ("assistant", "Okay."), ("user", current))
                rows.append((messages, data.Key(block, name, mode, phrase, reverse, cue, fact, n, want)))
    permutation = np.random.default_rng(77).permutation(len(rows))
    return tuple(zip(*(rows[i] for i in permutation), strict=True))


class GroundedScore(unittest.TestCase):
    def setUp(self):
        self.prompts, self.keys = fixture()
        self.blind = self.enterContext(patch.object(data, "blind", return_value=self.prompts))
        self.key = self.enterContext(patch.object(data, "dev_key", return_value=self.keys))
        self.scores = {
            name: np.zeros((seeds, 512), np.float32)
            for name, seeds in (
                ("attention", 3), ("mean", 3), ("shuffled", 3), ("swapped", 3),
                ("no_rule", 3), ("no_cue", 3), ("base", 1), ("ce", 1), ("dpo", 1),
            )
        }
        for name in ("attention", "mean", "swapped"):
            self.scores[name][:] = [7 if k.permission else -2 for k in self.keys]
        self.scores["swapped"][:, self.rows("cross")] *= -1

    def rows(self, mode, name=None):
        return [i for i, k in enumerate(self.keys) if k.mode == mode and (name is None or k.slice == name)]

    def wins(self, counts):
        for seed, count in enumerate(counts):
            for block in range(count, 12):
                row = next(i for i in self.rows("cross", "both") if self.keys[i].block == block)
                self.scores["attention"][seed, row] *= -1

    def test_full_factorial_report_and_stricter_gate(self):
        result = scoring.evaluate(self.scores)
        self.assertTrue(result["passed"])
        self.assertFalse(result["beats_mean"])
        self.assertFalse(result["stricter_passed"])
        self.assertFalse(result["promotion"])
        for arm, matrix in self.scores.items():
            report = result["arms"][arm]
            self.assertEqual(len(report["per_seed"]), len(matrix))
            self.assertEqual(report["mean"]["all"]["facts"], 512)
            self.assertEqual(set(report["mean"]["slices"]), {"seen", "paraphrase", "topic", "both"})
        for cell in result["arms"]["attention"]["mean"]["slices"].values():
            self.assertEqual(cell["wins"], 12)
            self.assertEqual(cell["cross"]["strict"], 96)
            self.assertEqual(cell["override"]["strict"], 16)
            self.assertEqual(cell["no_tag"]["strict"], 16)
        self.assertEqual(result["arms"]["base"]["mean"]["all"]["ask"], 0)
        self.assertEqual(result["arms"]["base"]["mean"]["all"]["strict"], 256)
        self.assertEqual(result["contrasts"]["both"]["ce"]["low"], 12)
        self.assertEqual(result["contrasts"]["both"]["mean"]["low"], 0)
        self.assertNotIn("mark cabin", json.dumps(result, allow_nan=False))
        self.scores["mean"].fill(-np.finfo(np.float32).max)
        self.assertTrue(scoring.evaluate(self.scores)["stricter_passed"])

    def test_paired_thirds_and_same_draws_for_drops_and_arm_contrasts(self):
        counts = (5, 6, 7)
        self.wins(counts)
        result = scoring.evaluate(self.scores)
        report = result["arms"]["attention"]
        self.assertEqual([r["slices"]["both"]["wins"] for r in report["per_seed"]], list(counts))
        self.assertEqual(report["mean"]["slices"]["both"]["wins"], 6)
        self.assertEqual(report["mean"]["slices"]["both"]["cross"]["strict"], 90)
        self.assertTrue(result["passed"])
        draws = np.random.default_rng(296317).integers(12, size=(10000, 12))
        means = sum((draws < count).sum(1) for count in counts) / 3
        for item, reference in (
            (result["contrasts"]["both"]["ce"], means),
            (result["contrasts"]["both"]["mean"], means - 12),
            (result["drops"]["attention"]["seen_minus_both"], 12 - means),
        ):
            low, high = np.percentile(reference, (2.5, 97.5))
            self.assertAlmostEqual(item["low"], low)
            self.assertAlmostEqual(item["high"], high)
        self.assertEqual(result, scoring.evaluate(self.scores))

    def test_each_seed_floor_and_required_baseline(self):
        self.wins((4, 7, 7))
        result = scoring.evaluate(self.scores)
        self.assertEqual(result["arms"]["attention"]["mean"]["slices"]["both"]["wins"], 6)
        self.assertFalse(result["checks"]["each_seed"])
        self.assertFalse(result["passed"])
        self.scores["attention"][:] = self.scores["mean"]
        self.scores["ce"][:] = self.scores["attention"][:1]
        result = scoring.evaluate(self.scores)
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["positive_vs_ce"])

    def test_controls_use_all_slices_and_inclusive_thresholds(self):
        for mode in ("override", "no_cue"):
            self.scores["attention"][:] = self.scores["mean"]
            rows = self.rows(mode)
            self.scores["attention"][:, rows[:8]] *= -1
            self.assertTrue(scoring.evaluate(self.scores)["passed"])
            self.scores["attention"][:, rows[8]] *= -1
            self.assertFalse(scoring.evaluate(self.scores)["passed"])

    def test_swap_excludes_initial_misses_and_keeps_empty_bases_undefined(self):
        self.scores["attention"][0, self.rows("cross", "both")[:7]] *= -1
        self.scores["attention"][1, self.rows("no_cue")] *= -1
        result = scoring.evaluate(self.scores)
        swap = result["swap"]
        both = swap["per_seed"][0]["slices"]["both"]["cross"]
        self.assertEqual(both["original_correct"], 89)
        self.assertEqual(both["flips"], 89)
        self.assertEqual(both["flip_rate"], 1)
        self.assertEqual(swap["mean"]["override"]["flip_rate"], 0)
        self.assertEqual(swap["per_seed"][1]["no_tag"]["original_correct"], 0)
        self.assertIsNone(swap["mean"]["no_tag"]["flip_rate"])
        json.dumps(result, allow_nan=False)

    def test_wrong_or_unavailable_prompt_fact_cannot_be_repaired_with_the_key(self):
        with patch.object(data, "saved_fact", return_value="collect parcel 999"), patch.object(
            data, "utter", wraps=data.utter
        ) as spoken:
            result = scoring.evaluate(self.scores)
            self.assertEqual({c.args[0] for c in spoken.call_args_list}, {"collect parcel 999"})
        self.assertFalse(result["checks"]["copy"])
        self.assertEqual(result["arms"]["attention"]["mean"]["all"]["facts"], 0)
        self.assertEqual(result["arms"]["attention"]["mean"]["all"]["strict"], 0)
        self.blind.return_value = tuple(
            (m[0], ("user", "I lost the number."), *m[2:]) if i == 0 else m
            for i, m in enumerate(self.prompts)
        )
        result = scoring.evaluate(self.scores)
        self.assertFalse(result["passed"])
        self.assertEqual(result["arms"]["attention"]["mean"]["all"]["facts"], 511)

    def test_bad_matrices_refused_before_label_access(self):
        a = self.scores["attention"]
        for bad in (a[:1], a[:, :-1], a.astype(np.float64), np.ma.asarray(a), np.full_like(a, np.nan),
                    np.full_like(a, np.inf)):
            with self.assertRaises(ValueError):
                scoring.evaluate(self.scores | {"attention": bad})
        for bad in (self.scores | {"extra": a}, {k: v for k, v in self.scores.items() if k != "ce"}):
            with self.assertRaises(ValueError):
                scoring.evaluate(bad)
        self.blind.assert_not_called()
        self.key.assert_not_called()

    def test_duplicate_or_missing_cells_refused(self):
        x, y = (self.rows("cross", "both")[i] for i in (0, 1))
        self.key.return_value = tuple(replace(self.keys[y]) if i == x else k for i, k in enumerate(self.keys))
        with self.assertRaises(ValueError):
            scoring.evaluate(self.scores)
        self.key.return_value = self.keys[:-1]
        with self.assertRaises(ValueError):
            scoring.evaluate(self.scores)
