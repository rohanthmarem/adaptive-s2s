from copy import deepcopy
from unittest import TestCase

import numpy as np

from scripts import v6_polyglot_mix as mix


class BlendTests(TestCase):
    def setUp(self):
        self.values = {
            name: np.arange(8, dtype=np.float32).reshape(2, 4) + 100 * i
            for i, name in enumerate(mix.NAMES)
        }

    def test_budget(self):
        for arm in mix.ARMS:
            batch = mix.join(self.values, arm, 4)
            self.assertEqual(batch.shape, (2, 20))
            np.testing.assert_array_equal(batch[:, :4], self.values["small"])
            np.testing.assert_array_equal(batch[:, 4:8], self.values["wide_delta"])
            self.assertEqual(batch.dtype, np.float32)

    def test_paired_order(self):
        for arm, taps in (
            ("fusion", ("wf8", "poly4", "wf12", "poly8", "wf16", "poly12")),
            ("gated_mix", ("wf4", "poly4", "wf8", "poly8", "wf16", "poly12")),
            ("raw_fusion", ("wf8", "raw4", "wf12", "raw8", "wf16", "raw12")),
            ("acoustic", ("wf4", "wf8", "wf8", "wf12", "wf12", "wf16")),
        ):
            got = mix.join(self.values, arm, 4)
            np.testing.assert_array_equal(
                got[:, 8:], np.hstack([self.values[k][:, :2] for k in taps])
            )

    def test_unmixed_uses_same_bandwidth(self):
        for arm, tag in (("language", "poly"), ("raw_language", "raw")):
            expected = np.hstack([self.values[f"{tag}{k}"] for k in (4, 8, 12)])
            got = mix.join(self.values, arm, 4)
            np.testing.assert_array_equal(got[:, 8:], expected)

    def test_fail_closed(self):
        for fault in (
            np.zeros((2, 4)),
            np.zeros((2, 5), np.float32),
            np.full((2, 4), np.nan, np.float32),
            np.empty((0, 4), np.float32),
            np.ones((2, 4, 1), np.float32),
            np.ma.array(self.values["poly4"]),
        ):
            with self.subTest(fault=fault.shape), self.assertRaises(ValueError):
                mix.join(self.values | {"poly4": fault}, "raw_fusion", 4)
        for extra in (
            self.values | {"internal": self.values["small"]},
            {k: v for k, v in self.values.items() if k != "poly12"},
        ):
            with self.assertRaises(ValueError):
                mix.join(extra, "fusion", 4)
        for arm, rank in (("unknown", 4), ("fusion", 3), ("fusion", True), ("fusion", 0)):
            with self.assertRaises(ValueError):
                mix.join(self.values, arm, rank)


class Gates(TestCase):
    def setUp(self):
        self.names = ("self", "foreign", "empty", "repeated_current")
        self.domains = ("A", "B", "C")
        self.keys = mix.comparisons(self.names)
        self.effect = {
            "listener_ce": {"delta": -0.01, "ci": [-0.02, -0.001], "valid": 10000},
            "majority_accuracy": {"delta": -0.005, "ci": [-0.02, 0.01], "valid": 10000},
        }
        self.rows = {
            k: {d: deepcopy(self.effect) for d in (*self.domains, "equal_domain")}
            for k in self.keys
        }

    def gates(self):
        return mix.gates(self.rows, self.domains, self.names, 10000)

    def test_compare(self):
        self.assertEqual(len(mix.conditions(self.names)), 28)
        self.assertEqual(len(self.keys), 12)
        self.assertNotIn("fusion.self", self.keys)
        self.assertTrue(self.gates()["passed"])
        for label in ("gated.self", "late.self"):
            band = self.rows[label]["equal_domain"]["listener_ce"]["ci"]
            band[1] = 0
            self.assertFalse(self.gates()["passed"])
            band[1] = -0.001

    def test_noninferiority_and_size(self):
        equal = self.rows["late.self"]["equal_domain"]
        for field, value in (("majority_accuracy", -0.00501), ("listener_ce", -0.00999)):
            old = equal[field]["delta"]
            equal[field]["delta"] = value
            self.assertFalse(self.gates()["passed"])
            equal[field]["delta"] = old

    def test_positive_domains(self):
        for n, d in enumerate(self.domains):
            self.rows["late.self"][d]["listener_ce"].update(delta=0, ci=[-0.01, 0.01])
            self.assertEqual(self.gates()["passed"], n < 1)

    def test_attribution(self):
        for sub, key in (
            ("adaptation", "raw_fusion"),
            ("branch", "acoustic"),
            ("acoustic", "language"),
            ("history", "fusion.foreign"),
            ("history", "fusion.empty"),
        ):
            arm = key if "." in key else key + ".self"
            band = self.rows[arm]["equal_domain"]["listener_ce"]["ci"]
            band[1] = 0.01
            result = self.gates()
            self.assertTrue(result["passed"])
            self.assertFalse(result[sub])
            band[1] = -0.001
        self.rows["late.self"]["equal_domain"]["listener_ce"]["ci"][1] = 0.01
        self.assertFalse(
            any(self.gates()[k] for k in ("adaptation", "branch", "acoustic", "history"))
        )

    def test_invalid_intervals(self):
        for key, value in (
            ("valid", 9999),
            ("delta", np.nan),
            ("ci", [0.2, 0.1]),
            ("ci", [-1, np.inf]),
        ):
            self.rows["fusion.empty"]["A"]["listener_ce"][key] = value
            with self.assertRaises(ValueError):
                self.gates()
            self.rows["fusion.empty"]["A"] = deepcopy(self.effect)

    def test_missing(self):
        self.rows["late.self"].pop("C")
        with self.assertRaises(ValueError):
            self.gates()
        self.rows.pop("late.self")
        with self.assertRaises(ValueError):
            self.gates()
