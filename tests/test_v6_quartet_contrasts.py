import json
from unittest import TestCase

import numpy as np

from scripts.v6_quartet_contrasts import summarize


def arms(scores):
    return {
        "context": scores,
        "static": np.zeros_like(scores),
        "shuffled": scores[:, ::-1],
        "zero": np.zeros_like(scores),
    }


def repeated(matrix):
    scores = np.stack([matrix, matrix])
    result = summarize(arms(scores), arms(np.zeros_like(scores)), np.array([41, 2]), draws=3)
    return result["likelihood"]["arms"]


def panel():
    groups = np.array([8, 8, 8, 8, 19, 31, 31, 51, 51, 2**62 + 1], dtype=np.int64)
    hits = np.array([1, 1, 1, 0, 1, 0, 1, 0, 0, 1])
    other = np.array([0, 0, 0, 0, 1, 1, 1, 0, 1, 0])
    diagonals = {"context": hits, "static": hits * 0, "shuffled": other, "zero": hits * 0, "copy": hits}
    values = {name: x[:, None, None] * np.eye(4) for name, x in diagonals.items()}
    likelihood = {name: (x - 1).astype(np.float32) for name, x in values.items()}
    overlap = {name: 80 * x for name, x in values.items()}
    return likelihood, overlap, groups, hits, other


class QuartetRates(TestCase):
    def test_answer_bias_cancels_only_in_joint_comparisons(self):
        scores = -1 - np.arange(4) + 0.1 * np.eye(4)
        row = repeated(scores)["context"]
        self.assertEqual(row["top1"], 0.25)
        self.assertEqual(row["both"], 0)
        self.assertEqual(row["all4"], 0)
        self.assertEqual(row["direction"], 1)
        self.assertEqual(row["assignment"], 1)
        self.assertAlmostEqual(row["diagonal"], -2.4)
        self.assertAlmostEqual(row["off_diagonal"], -2.5)

    def test_three_cycle_beats_identity_despite_six_winning_pair_sums(self):
        scores = np.full((4, 4), -3.0)
        np.fill_diagonal(scores, -1)
        scores[[0, 1, 2], [1, 2, 0]] = 0
        row = repeated(scores)["context"]
        self.assertEqual(row["top1"], 0.25)
        self.assertEqual(row["both"], 0.5)
        self.assertEqual(row["direction"], 1)
        self.assertEqual(row["assignment"], 0)
        scores[2, 0] = -3
        tied = repeated(scores)["context"]
        self.assertEqual(tied["direction"], 1)
        self.assertEqual(tied["assignment"], 0)

    def test_margin_applies_to_each_row_and_to_joint_sums(self):
        for gap, single, joint in (
            (0, 0, 0),
            (0.5e-6, 0, 0),
            (1e-6, 0, 1),
            (np.nextafter(1e-6, np.inf), 1, 1),
        ):
            with self.subTest(gap=gap):
                x = np.stack([np.eye(4)] * 2)
                result = summarize(arms(gap * (x - 1)), arms(gap * x), np.array([2, 4]), draws=2)
                for domain in ("likelihood", "overlap"):
                    row = result[domain]["arms"]["context"]
                    for key in ("top1", "all4", "both"):
                        self.assertEqual(row[key], single)
                    for key in ("direction", "assignment"):
                        self.assertEqual(row[key], joint)

    def test_one_tied_opponent_loses_one_pair_and_one_row(self):
        scores = np.eye(4) - 1
        scores[0, 1] = 0
        row = repeated(scores)["context"]
        self.assertEqual(row["top1"], 0.75)
        self.assertEqual(row["all4"], 0)
        self.assertAlmostEqual(row["both"], 5 / 6)
        self.assertEqual(row["direction"], 1)

    def test_each_of_nine_derangements_is_graded_before_averaging(self):
        scores = np.eye(4)[[1, 0, 3, 2]] - 1
        row = repeated(scores)["permuted"]
        self.assertAlmostEqual(row["top1"], 1 / 3)
        self.assertAlmostEqual(row["all4"], 1 / 9)
        self.assertAlmostEqual(row["assignment"], 1 / 9)
        self.assertAlmostEqual(row["both"], 5 / 27)
        self.assertAlmostEqual(row["direction"], 13 / 27)
        self.assertAlmostEqual(row["diagonal"], -2 / 3)
        self.assertAlmostEqual(row["off_diagonal"], -7 / 9)


class PairedContrasts(TestCase):
    def test_two_groups_and_nonuniform_deranged_contrasts(self):
        x = np.eye(4)
        scores = np.stack([x, x, x[[1, 0, 3, 2]]])
        result = summarize(arms(scores - 1), arms(scores), np.array([7, 7, 12]))
        self.assertEqual(result["draws"], 10000)
        for domain in ("likelihood", "overlap"):
            change = result[domain]["paired"]["permuted"]
            for key, loss in (("both", 5 / 27), ("top1", 1 / 3), ("diagonal", 1 / 3)):
                self.assertAlmostEqual(change[key]["delta"], (2 - loss) / 3)
                self.assertAlmostEqual(change[key]["low"], -loss)
                self.assertEqual(change[key]["high"], 1)

    def test_intervals_match_resampling_whole_components_then_counting_queries(self):
        likelihood, overlap, groups, hits, other = panel()
        draws, seed = 37, 9203
        result = summarize(likelihood, overlap, groups, draws=draws, seed=seed)
        self.assertEqual(result["queries"], 10)
        self.assertEqual(result["components"], 5)
        self.assertEqual(result["margin"], 1e-6)
        ids = np.unique(groups)
        sampled = np.random.default_rng(seed).choice(ids, size=(draws, len(ids)))
        indices = [np.concatenate([np.flatnonzero(groups == g) for g in row]) for row in sampled]
        controls = {
            "static": hits,
            "shuffled": hits - other,
            "zero": hits,
            "copy": hits * 0,
            "permuted": hits,
        }
        for name, scale in (("likelihood", 1), ("overlap", 80)):
            block = result[name]
            self.assertEqual(set(block["paired"]), set(controls))
            self.assertEqual(set(block["arms"]), set(controls) | {"context"})
            self.assertAlmostEqual(block["arms"]["context"]["all4"], hits.mean())
            for control, differences in controls.items():
                estimates = [differences[i].mean() for i in indices]
                low, high = np.quantile(estimates, [0.025, 0.975], method="linear")
                for metric in ("top1", "both", "diagonal"):
                    change = block["paired"][control][metric]
                    factor = scale if metric == "diagonal" else 1
                    self.assertAlmostEqual(change["delta"], differences.mean() * factor)
                    self.assertAlmostEqual(change["low"], low * factor)
                    self.assertAlmostEqual(change["high"], high * factor)

    def test_order_invariance_repeatability_and_plain_json(self):
        likelihood, overlap, groups, _, _ = panel()
        order = [3, 1, 0, 2]

        def reordered(arms):
            return {k: v[::-1, order, :][:, :, order] for k, v in reversed(arms.items())}

        for x in [*likelihood.values(), *overlap.values(), groups]:
            x.setflags(write=False)
        expected = summarize(likelihood, overlap, groups, draws=1)
        self.assertEqual(expected["seed"], 291780)
        self.assertEqual(expected["draws"], 1)
        self.assertEqual(json.loads(json.dumps(expected, allow_nan=False)), expected)
        self.assertEqual(expected, summarize(likelihood, overlap, groups, draws=1))
        actual = summarize(reordered(likelihood), reordered(overlap), groups[::-1], draws=1)
        for name in ("likelihood", "overlap"):
            self.assertEqual(actual[name]["paired"], expected[name]["paired"])
            for arm, row in expected[name]["arms"].items():
                for key, rate in row.items():
                    self.assertAlmostEqual(actual[name]["arms"][arm][key], rate)
        pair = actual["overlap"]["paired"]["shuffled"]["diagonal"]
        self.assertEqual(pair["low"], pair["high"])

    def test_measurements_can_disagree_and_empty_overlap_rows_remain(self):
        x = np.repeat(np.eye(4)[None], 4, axis=0)
        overlap = x * 100
        overlap[1::2] = 0
        result = summarize(arms(x - 1), arms(overlap), np.array([1, 1, 5, 8]), draws=4)
        self.assertEqual(result["likelihood"]["arms"]["context"]["all4"], 1)
        for key in ("both", "all4", "top1", "direction", "assignment"):
            self.assertEqual(result["overlap"]["arms"]["context"][key], 0.5)
        self.assertEqual(result["overlap"]["arms"]["context"]["diagonal"], 50)

    def test_finite_log_scores_do_not_overflow_reductions(self):
        largest = np.finfo(np.float64).max
        x = np.stack([np.eye(4) - 1] * 2)
        result = summarize(arms(x * largest), arms(x + 1), np.array([10, 15]), draws=3)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["likelihood"]["arms"]["context"]["off_diagonal"], -largest)
        self.assertEqual(result["likelihood"]["paired"]["permuted"]["diagonal"]["high"], largest)


class InputValidation(TestCase):
    def test_scores_require_matching_complete_named_arms_and_finite_in_range_floats(self):
        x = np.zeros((2, 4, 4))
        valid = arms(x)
        groups = np.array([0, 9])
        with self.assertRaises(ValueError):
            summarize(valid | {"extra": x}, valid, groups, draws=3)
        for invalid in (None, {}, {"context": x}, valid | {"permuted": x}, valid | {1: x}):
            with self.assertRaises(ValueError):
                summarize(invalid, invalid, groups, draws=3)
        for bad in (
            x.tolist(),
            x[0],
            x[:1],
            x[:, :, :3],
            x.astype(np.float16),
            x.astype(int),
            np.ma.masked_all_like(x),
            np.full_like(x, np.nan),
            np.full_like(x, -np.inf),
            np.full_like(x, np.inf),
            x + 101,
        ):
            with self.assertRaises(ValueError):
                summarize(valid | {"zero": bad}, valid, groups, draws=3)
            with self.assertRaises(ValueError):
                summarize(valid, valid | {"context": bad}, groups, draws=3)
        with self.assertRaises(ValueError):
            summarize(arms(x + 1e-12), valid, groups, draws=3)
        with self.assertRaises(ValueError):
            summarize(valid, arms(x - 1e-12), groups, draws=3)

    def test_components_and_rng_validation(self):
        scores = arms(np.zeros((2, 4, 4)))
        for invalid in (
            [1, 2],
            np.array([-1, 1]),
            np.array([5, 5]),
            np.array([0, 1], np.int32),
            np.array([0.0, 1.0]),
            np.array([0]),
            np.array([[0, 1]]),
            np.ma.masked_all(2, np.int64),
        ):
            with self.assertRaises(ValueError):
                summarize(scores, scores, invalid, draws=2)
        for draws, seed in ((0, 2), (1, -1), (True, 3), (1, False), (1.5, 3), (1, 3.0)):
            with self.assertRaises(ValueError):
                summarize(scores, scores, np.array([0, 1]), draws=draws, seed=seed)
