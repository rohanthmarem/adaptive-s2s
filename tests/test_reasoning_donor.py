import hashlib
import json
import unittest
from fractions import Fraction
from itertools import product
from unittest.mock import Mock, patch

import numpy as np

from scripts import reasoning_donor as entry
from scripts import reasoning_donor_metrics as m


def fixture():
    pairs = [(0, 2), (0, 1)]
    order = sorted([(0, 1), (2, 0), (1, 0), (0, 2)],
                   key=lambda p: hashlib.sha256(("P97:%d:%d" % p).encode()).digest())
    rows = [{"speaker": "fixture_actor", "script_id": "cremad_X", "delivery": name, "target_reply": reply}
            for name, reply in (("neutral", "c"), ("sad", "a"), ("angry", "d"))]
    panel = {"clips": rows, "pairs": pairs, "choices": {"cremad_X": list("abcde")}}
    x = np.zeros((3, 1, 964), np.float32)
    x[:, 0, 0] = [1, 2, 3]
    x[..., -4:-2] = 0.08
    mask = np.ones((3, 1), bool)
    observed = {"g960": x, "g8": x[..., :8].copy(), "valid": mask}
    proxy = {"continued": x[..., -388:].copy()}
    candidates = np.array([[[i, 248046, 248044] for i in range(5)]] * 3, np.int32)
    language = {"text": np.full((3, 1), 7, np.int32), "candidates": candidates,
                "audio": np.array([[248070, 248076, 248076, 248071]] * 3, np.int32)}
    i, j = np.array(order).T
    swapped = x[i].copy()
    swapped[..., :-4] = x[j, :, :-4]
    fixed = {"g960": swapped, "valid": mask[i], "audio": language["audio"][i], "candidates": candidates[i]}
    census = {"clips": 3, "pairs": 2, "directed_swaps": 4, "actors": 1, "scripts": ["X"],
              "active_slots": 3, "ticks": 3, "unique_neutral": 1, "unique_expressive": 2, "options_per_script": 5}
    return panel, order, observed, proxy, language, fixed, census


def prefer(columns):
    scores = np.full((len(columns), 5), -3, np.float32)
    scores[np.arange(len(columns)), columns] = -1
    return scores


class DiagnosticTest(unittest.TestCase):
    def setUp(self):
        self.pack = fixture()
        self.d = m.design(*self.pack)
        self.a = {name: prefer([2, 2, 2]) for name in m.NATIVE}
        self.a["g960"] = prefer([2, 0, 3])
        self.a["fixed_swap"] = prefer([self.d.target[j] for _, j in self.pack[1]])

    def report(self):
        return m.diagnostic(self.d, self.a, self.a)

    def test_orientation_and_overlap(self):
        report = self.report()
        self.assertNotIn("fixture_actor", json.dumps(report, allow_nan=False))
        self.assertEqual(report["native_clip_rank"]["g960"]["unique_target_rank"], [3, 0, 0, 0, 0])
        for key in ("all_five", "within_pair"):
            view = report[key]
            self.assertEqual(view["joint"]["positive"], 2)
            self.assertEqual(view["donor_margin_change"]["worse_direction"]["minimum"], 4)
            self.assertEqual(view["donor_minus_opposite"]["difference"]["actor_macro"]["ratio"], [1, 1])
            for arm in ("text", "no_content"):
                self.assertIsNone(view["native_controls"][arm]["g960_minus_control"])
            controls = view["native_controls"]
            self.assertIsNone(controls["timing"]["g960_minus_control"]["difference"]["pooled"])
            self.assertEqual(controls["g8"]["g960_minus_control"]["difference"]["positive"], 2)
            self.assertTrue(all(c["four_cell"] is None for c in controls.values()))
        prior = {k: {"unique": {"clips": 3, "top_choice": 3 if k == "g960" else 1},
                     "primary": {"pairs": 2, "both": 2 if k == "g960" else 0}} for k in m.NATIVE}
        prior["fixed_swap"] = {"primary": {"pairs": 2, "both": 0, "opposite": 2}, "directed_rows": 4}
        m.reconcile(report, prior)
        prior["fixed_swap"]["primary"]["both"] = 2
        with self.assertRaises(ValueError):
            m.reconcile(report, prior)

    def test_receiver_and_replay_rounding(self):
        self.a["fixed_swap"] = prefer([self.d.target[i] for i, _ in self.pack[1]])
        replay = {k: v.copy() for k, v in self.a.items()}
        replay["fixed_swap"][0, self.d.target[self.pack[1][0][0]]] -= 4e-6
        view = m.diagnostic(self.d, self.a, replay)["within_pair"]
        self.assertEqual(view["both_native_and_receiver_following"]["positive"], 2)
        self.assertEqual(view["joint"]["positive"], 0)
        change = view["donor_margin_change"]
        self.assertEqual(change["worse_direction"]["tie"], 2)
        self.assertEqual(sum(change[k]["sign_disagreements_on_replay"]
                             for k in ("toward_neutral", "toward_expressive")), 1)

    def test_pair_only_and_unchanged_intervention(self):
        self.a["fixed_swap"][:, 4] = -0.5
        report = self.report()
        self.assertEqual(report["all_five"]["joint"]["positive"], 0)
        self.assertEqual(report["within_pair"]["joint"]["positive"], 2)
        self.pack[5]["g960"][0, :, 0] = self.pack[2]["g960"][self.pack[1][0][0], :, 0]
        self.d = m.design(*self.pack)
        report = self.report()
        self.assertEqual(report["eligibility"]["both_changed"]["positive"], 1)
        self.assertEqual(report["within_pair"]["both_native"]["positive"], 2)
        self.assertEqual(report["within_pair"]["joint"]["positive"], 1)
        self.assertEqual(report["within_pair"]["joint"]["n"], 2)

    def test_opposite_can_win_and_movement_can_be_negative(self):
        self.a["g960"] = prefer([0, 2, 2])
        self.a["fixed_swap"] = prefer([self.d.target[i] for i, _ in self.pack[1]])
        view = self.report()["all_five"]
        self.assertEqual(view["opposite_joint"]["positive"], 1)
        self.assertEqual(view["donor_minus_opposite"]["difference"]["negative"], 1)
        self.assertEqual(view["donor_margin_change"]["worse_direction"]["negative"], 2)
        self.assertIsNone(view["joint_given_native"]["pooled"])

    def test_ties_and_unavailable_scores(self):
        self.assertEqual(m._levels(np.array([-m.EPS, 0, m.EPS]))["tie"], 3)
        self.a["g960"].fill(-1)
        view = self.report()["within_pair"]
        self.assertEqual(view["joint"]["positive"], 0)
        self.assertIsNone(view["joint_given_native"]["actor_macro"])
        for bad in (np.nan, np.inf, 0.1):
            self.a["g960"][0, 0] = bad
            with self.assertRaises(ValueError):
                self.report()
        self.a["g960"] = prefer([2, 0, 3])
        with self.assertRaises(ValueError):
            m.diagnostic(self.d, self.a, self.a | {"g960": prefer([2, 0, 1])})
        self.a.pop("g8")
        with self.assertRaises(ValueError):
            self.report()

    def test_damaged_design(self):
        for field, key, index, value in (
            (5, "g960", (0, 0, -1), 1), (5, "valid", (0, 0), False),
            (4, "candidates", (0, 0, 0), 248044), (4, "candidates", (0, 0, 1), 2),
            (4, "candidates", (0, 0, 0), 1), (4, "text", (1, 0), 5), (2, "g8", (0, 0, 0), np.nan),
        ):
            pack = fixture()
            pack[field][key][index] = value
            with self.assertRaises(ValueError):
                m.design(*pack)
        for order in (self.pack[1][::-1], [], [self.pack[1][0]] * 4):
            with self.assertRaises(ValueError):
                m.design(self.pack[0], order, *self.pack[2:])
        self.pack[0]["clips"][1]["target_reply"] = "c"
        with self.assertRaises(ValueError):
            m.design(*self.pack)

    def test_cluster_balance_and_enumeration(self):
        keys = [("a", "x"), ("a", "x"), ("a", "y"), ("b", "x"), ("c", "y")]
        effect = m.describe(keys, [1, 1, 0, -1, 0], paired=True)
        self.assertEqual(effect["actor_macro"]["ratio"], [-1, 9])
        self.assertEqual(effect["pooled"]["ratio"], [1, 5])
        self.assertEqual(effect["leave_one_script"]["y"]["actor_macro"]["ratio"], [0, 1])
        self.assertEqual(len(effect["leave_one_actor_macro"]), 3)
        self.assertIsNone(effect["median_95"])
        values = [Fraction(2, 3), Fraction(-1), Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(0)]
        tail = sum(abs(sum(v * s for v, s in zip(values, signs))) >= abs(sum(values))
                   for signs in product((-1, 1), repeat=len(values)))
        summary = m.uncertainty(values)
        self.assertEqual(summary["exact_sign_flip"]["tail"], tail)
        self.assertGreaterEqual(summary["median_95"]["coverage"], 0.95)
        self.assertIsNone(m.uncertainty([])["exact_sign_flip"])

    def test_missing_reverification_denies_array_access(self):
        replay, lock = Mock(), Mock()
        lock.CHAIN, lock.PLAN_SHA = ("sources", "reverified"), "pin"
        lock.plan.return_value = {"original": {"pins": {"stop": "stop"}}}
        lock.read.side_effect = FileNotFoundError()
        plan = {"provenance": {"prerequisites": lock.CHAIN, "replay_plan_sha256": "pin",
                               "original_stop_sha256": "stop"}}
        with self.assertRaises(FileNotFoundError):
            entry.verified(plan, replay, lock)
        replay.identity.assert_not_called()

    def test_create_only(self):
        with patch.object(entry, "OUTPUT") as path, patch.object(entry.old, "require_local"), \
                patch.object(entry, "sources") as sources:
            path.exists.return_value = True
            with self.assertRaises(ValueError):
                entry.run()
            sources.assert_not_called()
