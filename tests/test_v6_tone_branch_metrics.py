import json
import unittest
from pathlib import Path

import numpy as np

from scripts import v6_tone_branch_metrics as scorer


def decode(ids):
    if type(ids) is not list or not ids or any(type(i) is not int or i < 0 or i > 8 for i in ids):
        raise AssertionError("Expected a list of content tokens only")
    vocabulary = ("", "aaaaaa", "bbbbbb", "cccccc", "dddddd", " ", "AAA AAA", "x", "y")
    return "".join(vocabulary[i] for i in ids)


def fixture():
    plan = json.loads(Path("experiments/encoder_v6/tone_branch_plan.json").read_bytes())
    stops = [248046, 248044]
    targets = np.full((73, 4, 192), -1, np.int64)
    targets[:, :, 0] = np.arange(1, 5)
    targets[:, :, 1] = stops[0]
    branch = np.broadcast_to(np.eye(4) - 2, (73, 4, 4)).copy()
    return {
        "likelihood": {
            "branch": branch,
            "rotated": branch.copy(),
            "context": np.full_like(branch, -1),
        },
        "generated": {
            "rotated": np.repeat(targets[:, 1:2], 4, axis=1),
            "context": np.repeat(targets[:, :1], 4, axis=1),
            "branch": targets.copy(),
        },
        "targets": targets,
        "components": np.arange(73, dtype=np.int64) % 3,
        "stops": stops,
        "decode": decode,
        "plan": plan,
    }


class ToneBranchMetricTests(unittest.TestCase):
    def test_real_shape_and_direction_of_each_gate(self):
        data = fixture()
        data["generated"]["branch"][:, 0, 0] = 6
        data["targets"][:, 0, 1:3] = [5, data["stops"][0]]
        result = scorer.evaluate(**data)
        json.dumps(result, allow_nan=False)
        self.assertFalse(result["promote"])
        self.assertTrue(result["gate"]["passed"])
        self.assertEqual(len(result["gate"]["checks"]), 5)
        metrics = result["metrics"]
        self.assertEqual(
            (metrics["queries"], metrics["components"], metrics["pairs"]), (73, 3, 438)
        )
        self.assertEqual((metrics["draws"], metrics["seed"]), (10000, 291780))
        for domain, diagonal in (("likelihood", -1), ("overlap", 100)):
            panel = metrics[domain]
            self.assertEqual(set(panel["arms"]), {"context", "rotated", "branch"})
            self.assertEqual(set(panel["paired"]), {"context", "rotated"})
            branch = panel["arms"]["branch"]
            self.assertEqual(branch["diagonal"], diagonal)
            self.assertEqual(branch["both_count"], 438)
            self.assertEqual(branch["top1_count"], 292)
            self.assertEqual(branch["assignment_count"], 73)
            for metric in ("both", "top1", "assignment", "all4", "direction"):
                self.assertEqual(branch[metric], 1)
            contrast = panel["paired"]["context"]["both"]
            self.assertEqual((contrast["delta"], contrast["low"], contrast["high"]), (1, 1, 1))
        self.assertEqual(metrics["likelihood"]["paired"]["rotated"]["both"]["low"], 0)
        self.assertEqual(metrics["overlap"]["paired"]["rotated"]["both"]["low"], 1)
        self.assertEqual(result["diagnostics"]["mean_reference_length"], 1.25)
        self.assertEqual(result["diagnostics"]["arms"]["context"]["same_reply_pairs"], 1)
        self.assertEqual(result["diagnostics"]["arms"]["branch"]["mean_generated_length"], 1)

    def test_strict_pair_can_fail_despite_correct_assignment_and_direction(self):
        one = np.eye(4) - 1
        one[0, 1] = -1e-6
        one[0, 2] = -np.nextafter(1e-6, 1)
        scores = {name: np.stack([one, one]) for name in ("context", "branch", "rotated")}
        overlap = {name: value + 1 for name, value in scores.items()}
        metrics = scorer._summarize(scores, overlap, np.array([0, 1]), 8, 0)
        arm = metrics["likelihood"]["arms"]["branch"]
        self.assertEqual(arm["both_count"], 10)
        self.assertAlmostEqual(arm["both"], 5 / 6)
        self.assertEqual(arm["top1"], 0.75)
        self.assertEqual(arm["assignment"], 1)
        self.assertEqual(arm["direction"], 1)
        self.assertEqual(arm["all4"], 0)

    def test_zero_net_pairs_in_every_component_cannot_give_a_positive_lower_bound(self):
        def matrix(successes):
            i, j = np.triu_indices(4, 1)
            values = np.zeros((4, 4))
            values[i[:successes], j[:successes]] = -1
            return values + values.T

        scores = {
            "branch": np.stack([matrix(i) for i in (5, 0, 0)] * 2),
            "context": np.stack([matrix(i) for i in (0, 4, 1)] * 2),
        }
        scores["rotated"] = scores["context"].copy()
        overlap = {k: v + 1 for k, v in scores.items()}
        metrics = scorer._summarize(scores, overlap, np.repeat([0, 1], 3), 50, 83)
        paired = metrics["likelihood"]["paired"]["context"]["both"]
        self.assertEqual((paired["low"], paired["delta"], paired["high"]), (0, 0, 0))
        self.assertEqual((paired["branch_only"], paired["control_only"]), (10, 10))

    def test_mixed_paired_outcomes_use_one_query_weighted_component_sample(self):
        groups = np.array([2, 2, 2, 7, 13, 41, 43, 97], dtype=np.int64)
        success = {
            "branch": np.array([1, 1, 1, 1, 0, 0, 0, 1]),
            "context": np.array([0, 0, 0, 1, 1, 0, 1, 0]),
            "rotated": np.array([1, 1, 1, 0, 0, 1, 0, 0]),
        }
        scores = {k: x[:, None, None] * np.eye(4) - 1 for k, x in success.items()}
        overlap = {k: 100 * (v + 1) for k, v in scores.items()}
        metrics = scorer._summarize(scores, overlap, groups, 37, 839)
        samples = np.random.default_rng(839).choice(np.unique(groups), size=(37, 6))
        for control in ("context", "rotated"):
            delta = success["branch"] - success[control]
            means = [np.concatenate([delta[groups == k] for k in row]).mean() for row in samples]
            low, high = np.quantile(means, [0.025, 0.975], method="linear")
            for domain in ("likelihood", "overlap"):
                paired = metrics[domain]["paired"][control]
                for key in ("both", "top1", "assignment", "diagonal"):
                    scale = 100 if (domain, key) == ("overlap", "diagonal") else 1
                    self.assertAlmostEqual(paired[key]["delta"], scale * delta.mean())
                    self.assertAlmostEqual(paired[key]["low"], scale * low)
                    self.assertAlmostEqual(paired[key]["high"], scale * high)
        both = metrics["likelihood"]["paired"]["context"]["both"]
        self.assertEqual((both["branch_only"], both["control_only"]), (24, 12))
        self.assertEqual((both["both_correct"], both["neither_correct"]), (6, 6))
        self.assertEqual((both["branch_count"], both["control_count"]), (30, 18))

    def test_stops_empty_union_and_pooled_repetitions(self):
        data = fixture()
        first, second = data["stops"]
        rows = data["generated"]["branch"][0]
        rows[0] = -1
        rows[0, 0] = second
        rows[1] = 5
        rows[2] = 7
        rows[2, -1] = first
        rows[3, :5] = [8, 8, 8, 8, second]
        result = scorer.evaluate(**data)
        arm = result["diagnostics"]["arms"]["branch"]
        self.assertEqual(arm["replies"], 292)
        self.assertEqual(arm["empty_or_capped_count"], 2)
        self.assertEqual(arm["empty"], 2 / 292)
        self.assertEqual(arm["stopped"], 291 / 292)
        self.assertEqual(arm["capped"], 1 / 292)
        self.assertEqual(arm["mean_generated_length"], (288 + 192 + 191 + 4) / 292)
        self.assertEqual((arm["repeated_trigrams"], arm["trigrams"]), (378, 381))
        self.assertEqual(arm["trigram_repetition"], 378 / 381)
        self.assertFalse(result["gate"]["checks"]["trigram_repetition_vs_context"])
        self.assertFalse(result["gate"]["passed"])

    def test_quality_limits_are_inclusive_and_bounds_are_strict(self):
        metrics = {
            domain: {"paired": {k: {"both": {"low": 0.1}} for k in ("context", "rotated")}}
            for domain in ("likelihood", "overlap")
        }
        context = {"replies": 20, "empty_or_capped_count": 0, "repeated_trigrams": 0, "trigrams": 0}
        branch = context | {"empty_or_capped_count": 1, "repeated_trigrams": 1, "trigrams": 20}
        arms = {"context": context, "branch": branch}
        self.assertTrue(scorer._gate(metrics, arms)["passed"])
        for field in ("empty_or_capped_count", "repeated_trigrams"):
            changed = arms | {"branch": branch | {field: 2}}
            self.assertFalse(scorer._gate(metrics, changed)["passed"])
        for domain, key in (("likelihood", "context"), ("overlap", "context"), ("overlap", "rotated")):
            bound = metrics[domain]["paired"][key]["both"]
            bound["low"] = 0
            self.assertFalse(scorer._gate(metrics, arms)["passed"])
            bound["low"] = 0.1

    def test_invalid_panels_fail_before_decode(self):
        data = fixture()
        data["decode"] = lambda _: self.fail("Decoded an invalid export")
        likelihood, generated = data["likelihood"], data["generated"]
        x, y = likelihood["context"], generated["branch"]
        for change in (
            {"likelihood": likelihood | {"zero": x}},
            {"generated": {"branch": y, "context": y}},
            {"likelihood": likelihood | {"branch": x.astype(np.float32)}},
            {"likelihood": likelihood | {"branch": np.ma.array(x)}},
            {"likelihood": likelihood | {"branch": x[:, :, :3]}},
            {"generated": generated | {"branch": y.astype(np.int32)}},
            {"generated": generated | {"branch": y[..., :-1]}},
            {"targets": y[:-1]},
            {"targets": np.repeat(y[:, :1], 4, axis=1)},
            {"components": np.zeros(73, dtype=np.int64)},
            {"components": -data["components"]},
            {"components": data["components"].astype(np.int32)},
            {"stops": [True, 1]},
            {"stops": [248044, 248044]},
            {"stops": [248046, 248320]},
        ):
            with self.assertRaises(ValueError):
                scorer.evaluate(**(data | change))
        for bad in (np.nan, np.inf, -np.inf, 1e-14):
            x[0, 0, 0] = bad
            with self.assertRaises(ValueError):
                scorer.evaluate(**data)
        x[0, 0, 0] = -1
        for panel, values in (
            (y, [-1, -1]),
            (y, [1, -1]),
            (y, [1, 248046, 2]),
            (y, [1, 248046, 248044]),
            (y, [248320, 248046]),
            (y, [-2, 248046]),
            (data["targets"], [248046, -1]),
            (data["targets"], [1, 248044]),
            (data["targets"], [248045, 248046]),
            (data["targets"], [1] * 192),
        ):
            row = panel[0, 0]
            old = row.copy()
            row[: len(values)] = values
            with self.assertRaises(ValueError):
                scorer.evaluate(**data)
            row[:] = old

    def test_reject_changed_rules_or_decoder(self):
        data = fixture()
        for key, value in (
            ("promote", True),
            ("strict_difference", 0),
            ("primary", ["likelihood.both"]),
            ("uncertainty", {"draws": 1, "seed": 3}),
            ("arms", ["context", "shuffled", "rotated"]),
            ("checks", {}),
            ("dev_queries", 72),
        ):
            plan = data["plan"]
            changed = plan | {"evaluation": plan["evaluation"] | {key: value}}
            with self.assertRaises(ValueError):
                scorer.evaluate(**(data | {"plan": changed}))
        for invalid in (None, lambda _: b"oops", lambda _: " ", lambda _: "collapsed"):
            with self.assertRaises(ValueError):
                scorer.evaluate(**(data | {"decode": invalid}))
