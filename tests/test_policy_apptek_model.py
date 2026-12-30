import unittest
from dataclasses import replace

import numpy as np

from scripts import policy_apptek_data as data
from scripts import policy_apptek_model as model
from scripts import policy_apptek_score as score


def fixture(size=12, prefix="test"):
    items = []
    for i in range(size):
        name = prefix + str(i // 2)
        training = prefix in {"train", "fit"}
        rate = 20000 if training else 16000
        a, b = ("f", "g") if training else ("agent", "customer")
        call = data.Call(name, "hcrc" if training else "en-AU", rate, rate * 2,
                         {a: name + "a", b: name + "c"}, {a: 0, b: 1} if training else {a: 2, b: 1},
                         (data.Segment(a, 0, rate // 2, "words"),
                          data.Segment(b, rate * 3 // 4, rate, "again")))
        row = data.anchor(call, 1)
        items.append(replace(row, token=prefix + str(i)))
    truth = np.arange(size) % 2
    rng = np.random.default_rng(120)
    bank = {k: rng.normal(size=(size, w)).astype("<f4") for k, w in (("large", 8192), ("small", 660), ("channel", 8))}
    bank["large"][:, 2048:] += truth[:, None] * 8.
    return items, bank, truth.tolist()


def predictions(items):
    p = [0.125, 0.875] * (len(items) // 2)
    arms = {name: [0.7] * len(items) for name in model.ARMS}
    arms["full"], arms["swap"] = p, p[::-1]
    return model.packet(items, arms)


class Transfer(unittest.TestCase):
    def test_controls_are_matched_and_no_held_scaling(self):
        train, train_bank, truth = fixture(12, "fit")
        held, held_bank, _ = fixture(8)
        fitted = model.train(train, train_bank, truth, lambda: None)
        actual = model.forecast(train, train_bank, fitted, held, held_bank, lambda: None)
        self.assertEqual(set(actual["arms"]), set(model.ARMS))
        self.assertEqual(actual["pairs"], [[0, 1], [2, 3], [4, 5], [6, 7]])
        self.assertTrue(all(held[i].dyad != held[j].dyad for i, j in enumerate(actual["permutation"])))
        changed = {k: v.copy() for k, v in held_bank.items()}
        changed["large"][1] = changed["large"][0]
        second = model.forecast(train, train_bank, fitted, held, changed, lambda: None)
        for arm in model.ARMS:
            if arm not in {"swap", "shuffled"}:
                self.assertAlmostEqual(second["arms"][arm][0], actual["arms"][arm][0])
            if arm in {"prior", "current", "history", "lexical", "timed", "channel", "cheap", "small", "missing"}:
                np.testing.assert_allclose(second["arms"][arm], actual["arms"][arm], atol=1e-10)
        self.assertGreater(actual["arms"]["full"][1], second["arms"]["full"][1])
        self.assertAlmostEqual(second["arms"]["full"][0], second["arms"]["swap"][0])

    def test_train_and_held_binding_checks(self):
        train, x, y = fixture(8, "train")
        held, z, forbidden = fixture(6)
        with self.assertRaises(ValueError):
            model.train(held, z, forbidden, lambda: None)
        with self.assertRaises(ValueError):
            model.train([replace(train[0], role="customer"), *train[1:]], x, y, lambda: None)
        fitted = model.train(train, x, y, lambda: None)
        with self.assertRaises(ValueError):
            model.forecast(train, x, fitted, [replace(held[0], role="g"), *held[1:]], z, lambda: None)
        with self.assertRaises(ValueError):
            model.forecast(train[::-1], x, fitted, held, z, lambda: None)
        changed = z["large"].copy()
        changed[1, 1] = np.nan
        with self.assertRaises(ValueError):
            model.forecast(train, x, fitted, held, dict(z, large=changed), lambda: None)
        with self.assertRaises(ValueError):
            model.forecast(train, x, fitted, [replace(held[0], caller=train[0].agent), *held[1:]], z, lambda: None)


class Scoring(unittest.TestCase):
    def test_dyad_mean_and_unscored_are_not_row_means_or_free_wins(self):
        xs, _, _ = fixture(4)
        raw = predictions(xs)
        raw["arms"]["full"] = [1., 1., .5, .1]
        result = score.grade(xs, raw, ["self", "agent", "quiet", "censored"], lambda: None)
        self.assertEqual(result["offered"], 4)
        self.assertEqual(result["scored"], 3)
        self.assertEqual(result["outcomes"]["censored"], 1)
        self.assertEqual(result["matched"]["pairs"], 1)
        self.assertEqual(result["matched"]["discordant"], 1)
        self.assertEqual(result["matched"]["arms"]["full"]["concordance"], .5)
        arm = result["arms"]["full"]
        self.assertAlmostEqual(arm["brier"], .375)
        self.assertAlmostEqual(arm["cost"], .5)
        self.assertEqual(arm["self_alarms"], 1)
        self.assertEqual(arm["quiet_alarms"], 0)
        self.assertEqual(result["status"], "insufficient_support")

    def test_joint_gate_and_swap_effect(self):
        items, _, _ = fixture(224)
        refs = ["self", "agent"] * 112
        forecasts = predictions(items)
        result = score.grade(items, forecasts, refs, lambda: None)
        self.assertEqual(result["status"], "meets_registered_checks")
        self.assertEqual(result["matched"]["discordant_dyads"], 112)
        self.assertAlmostEqual(result["matched"]["arms"]["swap"]["concordance"], 0.)
        self.assertGreater(result["matched"]["swap"]["lower"], 0.)
        forecasts["arms"]["small"] = forecasts["arms"]["full"]
        self.assertEqual(score.grade(items, forecasts, refs, lambda: None)["status"], "criteria_not_met")

    def test_all_unresolved_and_incomplete_prediction_routes(self):
        items, _, _ = fixture()
        report = score.grade(items, predictions(items), ["tie"] * len(items), lambda: None)
        self.assertEqual(report["status"], "insufficient_support")
        self.assertEqual(report["scored"], 0)
        self.assertIsNone(report["matched"]["arms"]["full"]["concordance"])
        for bad in ("pairs", "permutation", "tokens_sha256", "arms"):
            p = predictions(items)
            p[bad] = []
            with self.assertRaises(ValueError):
                score.grade(items, p, ["agent"] * len(items), lambda: None)
        p = predictions(items)
        p["arms"]["full"].pop()
        with self.assertRaises(ValueError):
            score.grade(items, p, ["self"] * len(items), lambda: None)
