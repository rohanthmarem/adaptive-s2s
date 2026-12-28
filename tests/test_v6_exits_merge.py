import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.special import softmax


def state(v):
    return {
        "config": {"width": 2},
        "weights": {
            "center": torch.zeros(2),
            "scale": torch.ones(2),
            "head.weight": torch.tensor([[float(v), 1.0], [3.0, 2.0]]),
        },
    }


class ParameterMeanTest(unittest.TestCase):
    def test_equal_mass_streaming(self):
        from scripts.v6_exits_merge import average_parameters

        models = [state(i) for i in (1, 2, 9)]
        result = average_parameters(iter(models), 3)
        self.assertEqual(result["config"], models[0]["config"])
        for key, tensor in state(4)["weights"].items():
            torch.testing.assert_close(result["weights"][key], tensor)
        models[0]["weights"]["head.weight"][0, 0] = 100
        self.assertEqual(float(result["weights"]["head.weight"][0, 0]), 4)

    def test_no_substitute(self):
        from scripts.v6_exits_merge import average_parameters

        example = state(2)
        for bad in [[], [example], [example] * 3]:
            with self.assertRaises(ValueError):
                average_parameters(iter(bad), 2)
        for key, value in [
            ("center", torch.ones(2)),
            ("scale", torch.zeros(2)),
            ("head.weight", torch.ones(3)),
            ("head.weight", torch.ones(2, 2, dtype=torch.float64)),
            ("head.weight", torch.full((2, 2), float("nan"))),
            ("unexpected", torch.ones(2)),
        ]:
            other = copy.deepcopy(example)
            other["weights"][key] = value
            with self.subTest(name=key), self.assertRaises(ValueError):
                average_parameters(iter([example, other]), 2)
        for other in [
            {**example, "config": {"width": 3}},
            {"calibration": {}, **example},
            state(float("inf")),
        ]:
            with self.assertRaises(ValueError):
                average_parameters(iter([other, example]), 2)

    def test_membership(self):
        from scripts.v6_exits_merge import members

        rows = members("wide", "both")
        self.assertEqual(
            rows, [f"wide.{m}.{s}" for s in (32677, 51701, 92531) for m in ("final", "shared")]
        )
        self.assertEqual(
            members("continued", "shared"), [f"continued.shared.{s}" for s in (32677, 51701, 92531)]
        )
        for args in [("wide", "top"), ("wrong", "shared")]:
            with self.assertRaises(ValueError):
                members(*args)

    def test_source_integrity(self):
        from scripts.v6_cache import digest
        from scripts.v6_exits_merge import merge

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = {}
            for n, name in enumerate(["a", "b"]):
                p = root / (name + ".pt")
                torch.save(state(n), p)
                runs[name] = {"weights": digest(p)}
            actual = merge(root, runs, ["a", "b"])
            self.assertEqual(actual["weights"]["head.weight"][0, 0].item(), 0.5)
            with self.assertRaises(ValueError):
                merge(root, runs, ["a", "a"])
            p.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                merge(root, runs, ["a", "b"])

    def test_development_binding(self):
        from scripts.v6_exits_merge import network_seal

        a, b = state(1), state(1)
        self.assertEqual(network_seal(a), network_seal(b))
        self.assertNotEqual(network_seal(a), network_seal(state(3)))
        b["config"]["width"] += 1
        self.assertNotEqual(network_seal(a), network_seal(b))


class ProbabilityMeanTest(unittest.TestCase):
    def test_probability_mix_and_offset_invariance(self):
        from scripts.v6_exits_merge import ensemble

        rng = np.random.default_rng(92)
        values = [{h: rng.normal(size=(5, 8)) * 5 for h in ("actor", "listener")} for _ in range(6)]
        values[2]["actor"] += 1e4
        values[3]["listener"][2, 1] = -1e4
        avg = ensemble(values, 5)
        for h in avg:
            expected = np.mean([softmax(r[h], axis=1) for r in values], axis=0)
            np.testing.assert_allclose(np.exp(avg[h]), expected, atol=1e-11)
            self.assertGreater(
                np.max(np.abs(expected - softmax(np.mean([r[h] for r in values], axis=0), axis=1))),
                0.05,
            )
        with self.assertRaises(ValueError):
            ensemble(values[:-1], 5)
        with self.assertRaises(ValueError):
            ensemble(values, 4)
        values[-1]["listener"][2, 1] = np.nan
        with self.assertRaises(ValueError):
            ensemble(values, 5)

    def test_six_way_agreement(self):
        from scripts.v6_exits_merge import ensemble

        a = np.array([[-10000.0] * 7 + [1.0]])
        result = ensemble([{"actor": a, "listener": a}] * 6, 1)
        np.testing.assert_allclose(result["actor"], a - 1)
        np.testing.assert_array_equal(result["actor"], result["listener"])

    def test_groups(self):
        from scripts.v6_exits_merge_score import comparisons

        tests = comparisons()
        self.assertEqual(len(tests), len(set(tests)))
        self.assertIn(("wide.both.12", "wide.final.12.mean"), tests)
        self.assertIn(("wide.both.12", "wide.ensemble.12"), tests)
        self.assertIn(("wide.both.8", "continued.both.8"), tests)
        self.assertIn(("wide.both.4", "wide.both.12"), tests)
        self.assertIn(("wide.final.4", "wide.final.4.mean"), tests)
        self.assertIn(("wide.both.4", "wide.shared.4.32677"), tests)


class MergeDecisions(unittest.TestCase):
    def test_every_gate_is_binding(self):
        from scripts.v6_exits_merge_score import gate

        delta = {"delta": -0.02, "ci": [-0.03, -0.01]}
        row = {"listener_ce": delta, "majority_accuracy": {"delta": 0.0}}
        primary = {d: copy.deepcopy(row) for d in ["cremad", "ravdess", "italian", "equal_domain"]}
        effects = {
            "wide.both.12-" + arm: copy.deepcopy(primary)
            for arm in [
                "continued.both.12",
                "wide.ensemble.12",
                "mixed.matched.mean",
                "wide.final.12.mean",
            ]
        }
        self.assertTrue(all(gate(effects).values()))
        for other, domain, metric, field, value in [
            ("wide.final.12.mean", "cremad", "listener_ce", "delta", 0),
            ("wide.final.12.mean", "italian", "majority_accuracy", "delta", -0.02),
            ("wide.final.12.mean", "equal_domain", "listener_ce", "delta", -0.009),
            ("wide.final.12.mean", "equal_domain", "listener_ce", "ci", [-0.02, 0]),
            ("continued.both.12", "equal_domain", "listener_ce", "delta", 0.0),
            ("mixed.matched.mean", "equal_domain", "listener_ce", "delta", -0.004),
            ("wide.ensemble.12", "equal_domain", "listener_ce", "delta", 0.016),
        ]:
            changed = copy.deepcopy(effects)
            changed["wide.both.12-" + other][domain][metric][field] = value
            with self.subTest(arm=other, domain=domain, metric=metric, field=field):
                self.assertEqual(list(gate(changed).values()).count(False), 1)
