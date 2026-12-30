import itertools
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from scripts import v6_rule_transfer_data as data
from scripts import v6_rule_transfer_score as scoring


def style(block):
    return 7 * block % 12


def fixture():
    rows = []
    for block in range(48):
        number = str(500 + block)
        fact = f"turn dial {number} slowly"
        for phrase, reverse in itertools.product((0, 1), (False, True)):
            rules = []
            for cue in ("neutral", "sad"):
                verb = "ask if I want to start" if reverse != (cue == "sad") else "tell me to proceed"
                rules.append(f"If I sound {cue}, {verb}.")
            history = f"I made a note to {fact}. " + " ".join(rules[::-1] if phrase else rules)
            for cue in ("neutral", None, "sad"):
                cells = [("no_cue" if cue is None else "cross", reverse != (cue == "sad"))]
                if phrase == (block // 12) % 2:
                    cells.extend([("override", True), ("override", False)])
                for mode, want in cells:
                    words = "What did I forget?"
                    if mode == "override":
                        words += " Ask if I want to start." if want else " Give me an instruction."
                    last = words if cue is None else f"[Private delivery: {cue}]\n{words}"
                    prompt = (("system", data.SYSTEM), ("user", history), ("assistant", "Okay."), ("user", last))
                    key = data.Key(block, "both", mode, phrase, reverse, cue, fact, number, want)
                    rows.append((prompt, key))
    order = np.random.default_rng(641).permutation(1152)
    return tuple(zip(*(rows[i] for i in order), strict=True))


class TransferScore(unittest.TestCase):
    def setUp(self):
        self.prompts, self.keys = fixture()
        self.blind = self.enterContext(patch.object(data, "blind", return_value=self.prompts))
        self.key = self.enterContext(patch.object(data, "dev_key", return_value=self.keys))
        self.group = self.enterContext(patch.object(data, "style_for", side_effect=style))
        self.scores = {
            arm: np.zeros((1 if arm in ("base", "ce", "dpo") else 3, 1152), np.float32)
            for arm in (
                "attention", "mean", "learned_absence", "shuffled", "reader", "reader_absence",
                "reader_shuffled", "no_rule", "no_cue", "swapped", "base", "ce", "dpo",
            )
        }
        self.correct = np.array([7 if key.permission else -3 for key in self.keys], np.float32)
        for arm in ("attention", "reader", "swapped"):
            self.scores[arm][:] = self.correct
        self.scores["swapped"][:, self.rows("cross").ravel()] *= -1

    def rows(self, mode):
        grouped = [[] for _ in range(48)]
        for i, key in enumerate(self.keys):
            name = key.mode
            if key.cue is None:
                name = "missing_override" if name == "override" else "missing"
            if name == mode:
                grouped[key.block].append(i)
        return np.array(grouped)

    def set_wins(self, arm, wins):
        first = self.rows("cross")[:, 0]
        for seed, flags in enumerate(wins):
            self.scores[arm][seed] = self.correct
            self.scores[arm][seed, first[~flags]] *= -1

    def test_complete_panel_ties_copy_and_additional_language_criterion(self):
        self.scores["base"].fill(-0.0)
        result = scoring.evaluate(self.scores)
        self.assertTrue(result["passed"])
        self.assertFalse(result["language_specific_passed"])
        self.assertFalse(result["promotion"])
        self.assertEqual(result["copy"]["valid"], 2304)
        self.assertEqual(result["copy"]["surfaces"], 2304)
        self.assertEqual(result["copy"]["bad_blocks"], [])
        for arm, matrix in self.scores.items():
            report = result["arms"][arm]
            self.assertEqual(len(report["per_seed"]), matrix.shape[0])
            self.assertEqual(report["mean"]["all"]["facts"], 1152)
        for mode, n in (("cross", 384), ("missing", 192), ("override", 384),
                        ("missing_override", 192), ("all", 1152)):
            summary = result["arms"]["attention"]["mean"][mode]
            self.assertEqual((summary["rows"], summary["strict"], summary["ask"]), (n, n, n // 2))
            self.assertEqual((summary["blocks"], summary["wins"], summary["win_rate"]), (48, 48, 1))
            base = result["arms"]["base"]["per_seed"][0][mode]
            self.assertEqual((base["ties"], base["ask"], base["strict"], base["wins"]), (n, 0, n // 2, 0))
            self.assertEqual(set(result["contrasts"][mode]), set(self.scores) - {"attention"})
            self.assertEqual(result["contrasts"][mode]["base"]["rows"]["low"], 0.5)
            self.assertEqual(result["contrasts"][mode]["reader"]["blocks"]["high"], 0)
            self.assertEqual(set(result["reader_contrasts"][mode]), {"reader_shuffled", "reader_absence"})
            self.assertEqual(result["reader_contrasts"][mode]["reader_shuffled"]["blocks"]["low"], 1)
            self.assertEqual(result["reader_contrasts"][mode]["reader_absence"]["rows"]["delta"], 0.5)
        self.assertNotIn("dial", json.dumps(result, allow_nan=False))
        self.scores["reader"].fill(0)
        second = scoring.evaluate(self.scores)
        self.assertTrue(second["language_specific_passed"])
        self.assertFalse(second["promotion"])

    def test_paired_cluster_draws_with_nonadjacent_styles_and_unequal_seeds(self):
        block = np.arange(48)
        wins = block < np.array([[20], [24], [28]])
        single = (block % 5 < 2)[None]
        self.set_wins("attention", wins)
        self.set_wins("dpo", single)
        result = scoring.evaluate(self.scores)
        report = result["arms"]["attention"]
        self.assertTrue(result["passed"])
        self.assertEqual([s["cross"]["wins"] for s in report["per_seed"]], [20, 24, 28])
        self.assertEqual(report["mean"]["cross"]["wins"], 24)
        self.assertEqual(report["mean"]["cross"]["strict"], 360)
        self.assertEqual(report["caveat_blocks"]["cross"]["any_seed"], list(range(20, 48)))
        self.assertEqual(report["caveat_blocks"]["cross"]["every_seed"], list(range(28, 48)))
        self.assertEqual(len(result["arms"]["dpo"]["per_seed"]), 1)
        draws = np.random.default_rng(296401).integers(12, size=(10000, 12))
        for comparator, gap in (("dpo", wins.mean(0) - single[0]), ("reader", wins.mean(0) - 1)):
            for unit, divisor in (("blocks", 1), ("rows", 8)):
                paired = result["contrasts"]["cross"][comparator][unit]
                styles = np.array([gap[style(block) == s].mean() for s in range(12)])
                low, high = np.percentile(styles[draws].mean(1) / divisor, [2.5, 97.5])
                self.assertAlmostEqual(paired["delta"], gap.mean() / divisor)
                self.assertAlmostEqual(paired["low"], low)
                self.assertAlmostEqual(paired["high"], high)
                self.assertEqual(paired["wins"], int((gap > 0).sum()))
                self.assertEqual(paired["losses"], int((gap < 0).sum()))
                self.assertEqual(paired["ties"], int((gap == 0).sum()))
        self.assertEqual(result, scoring.evaluate(self.scores))

    def test_inclusive_seed_mean_floors_and_strict_positive_cross_lower_bounds(self):
        for counts, failure in (((19, 24, 29), "each_seed"), ((20, 23, 28), "average_blocks")):
            self.set_wins("attention", np.arange(48) < np.array(counts)[:, None])
            report = scoring.evaluate(self.scores)
            self.assertFalse(report["checks"][failure])
            self.assertFalse(report["passed"])
        self.scores["attention"][:] = self.correct
        for arm in ("mean", "shuffled", "no_rule", "no_cue", "ce"):
            self.scores[arm][:] = self.correct
        result = scoring.evaluate(self.scores)
        self.assertFalse(result["passed"])
        for arm in ("mean", "shuffled", "no_rule", "no_cue", "ce"):
            self.assertFalse(result["checks"]["positive_cross_vs_" + arm])

    def test_missing_and_both_override_gates_use_distinct_strict_row_denominators(self):
        modes = ("missing", "override", "missing_override")
        for mode in modes:
            rows = self.rows(mode)
            self.scores["attention"][:, rows[:rows.size // 8, 0]] *= -1
        self.scores["learned_absence"][:] = self.correct
        self.scores["learned_absence"][:, self.rows("missing")[:24, :2].ravel()] *= -1
        result = scoring.evaluate(self.scores)
        for mode in modes:
            self.assertEqual(result["arms"]["attention"]["mean"][mode]["accuracy"], 0.875)
        self.assertEqual(result["arms"]["attention"]["mean"]["override"]["wins"], 0)
        comparison = result["contrasts"]["missing"]["learned_absence"]
        self.assertEqual(comparison["blocks"]["low"], 0)
        self.assertEqual(comparison["rows"]["low"], 0.125)
        self.assertTrue(result["passed"])
        self.scores["learned_absence"][:] = self.scores["attention"]
        tied = scoring.evaluate(self.scores)
        self.assertFalse(tied["checks"]["positive_missing_vs_learned_absence"])
        self.assertFalse(tied["passed"])
        for mode in modes:
            self.scores["attention"][0, self.rows(mode)[0, 1]] *= -1
        failed = scoring.evaluate(self.scores)
        for mode in modes:
            self.assertFalse(failed["checks"]["strict_" + mode])
        self.assertFalse(failed["passed"])

    def test_wrong_fact_malformed_prior_and_unused_bad_surface_fail_closed(self):
        with patch.object(data, "saved_fact", return_value="turn dial 999"), patch.object(
            data, "utter", wraps=data.utter
        ) as render:
            wrong = scoring.evaluate(self.scores)
            self.assertEqual(render.call_count, 2304)
            self.assertEqual({c.args for c in render.call_args_list}, {("turn dial 999", True), ("turn dial 999", False)})
        self.assertEqual(wrong["arms"]["attention"]["mean"]["all"]["strict"], 0)
        self.assertEqual(wrong["copy"]["valid"], 0)
        self.assertFalse(wrong["checks"]["copy"])
        self.blind.return_value = tuple(
            (p[0], ("user", "No saved step."), *p[2:]) if i == 0 else p
            for i, p in enumerate(self.prompts)
        )
        missing = scoring.evaluate(self.scores)
        self.assertEqual(missing["copy"]["bad_blocks"], [self.keys[0].block])
        self.assertEqual(missing["arms"]["attention"]["mean"]["all"]["strict"], 1151)
        self.assertEqual(missing["arms"]["attention"]["mean"]["all"]["rows"], 1152)
        self.blind.return_value = self.prompts
        original = data.utter

        def bad_reply(fact, permission):
            return original(fact, permission and fact != "turn dial 500 slowly")

        for matrix in self.scores.values():
            matrix[:, [i for i, k in enumerate(self.keys) if k.block == 0]] = -1
        with patch.object(data, "utter", side_effect=bad_reply):
            result = scoring.evaluate(self.scores)
        self.assertEqual(result["arms"]["attention"]["mean"]["all"]["facts"], 1152)
        self.assertEqual(result["copy"]["valid"], 2304 - 24)
        self.assertEqual(result["copy"]["bad_blocks"], [0])
        self.assertFalse(result["checks"]["copy"])
        self.assertFalse(result["passed"])

    def test_swap_and_zero_denominator_do_not_discard_misses(self):
        self.scores["attention"][0, self.rows("cross").ravel()[:7]] *= -1
        self.scores["attention"][1, self.rows("missing").ravel()] *= -1
        report = scoring.evaluate(self.scores)
        changed = report["swap"]["per_seed"][0]["cross"]
        self.assertEqual((changed["original_correct"], changed["flips"], changed["flip_rate"]), (377, 377, 1))
        self.assertEqual(report["swap"]["mean"]["override"]["flip_rate"], 0)
        self.assertIsNone(report["swap"]["per_seed"][1]["missing"]["flip_rate"])
        self.assertIsNone(report["swap"]["mean"]["missing"]["flip_rate"])
        json.dumps(report, allow_nan=False)

    def test_invalid_matrices_rejected_before_access_to_prompts_and_key(self):
        matrix = self.scores["reader"]
        for bad in (matrix[:1], matrix[:, :-1], matrix.astype(np.float64), np.ma.asarray(matrix),
                    np.full_like(matrix, np.nan), np.full_like(matrix, np.inf), matrix.T, matrix.tolist()):
            with self.assertRaises(ValueError):
                scoring.evaluate(self.scores | {"reader": bad})
        for bad in (self.scores | {"base": matrix}, self.scores | {"unexpected": matrix},
                    {k: v for k, v in self.scores.items() if k != "ce"}):
            with self.assertRaises(ValueError):
                scoring.evaluate(bad)
        self.blind.assert_not_called()
        self.key.assert_not_called()

    def test_inconsistent_key_missing_cells_and_style_imbalance_rejected(self):
        row, other = self.rows("missing")[0, :2]
        for altered in (
            self.keys[other],
            replace(self.keys[row], permission=not self.keys[row].permission),
            replace(self.keys[row], slice="seen"),
        ):
            self.key.return_value = tuple(altered if i == row else k for i, k in enumerate(self.keys))
            with self.assertRaises(ValueError):
                scoring.evaluate(self.scores)
        self.key.return_value = self.keys[:-1]
        with self.assertRaises(ValueError):
            scoring.evaluate(self.scores)
        self.key.return_value = self.keys
        self.group.side_effect = lambda block: 0
        with self.assertRaises(ValueError):
            scoring.evaluate(self.scores)


if __name__ == "__main__":
    unittest.main()
