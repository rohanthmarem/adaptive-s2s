import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts import v6_consensus_reader as reader
from scripts import v6_consensus_score as grading


class Checkpoints(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.data = self.block()
        self.cfg = reader.CFG | {
            "rank": 2,
            "hidden": 7,
            "fusion": 6,
            "batch": 12,
            "epochs": 2,
        }
        history = np.full((2, 12, reader.ref.HISTORY), -1, np.int32)
        self.panel = reader.ref.Data(
            self.data, self.block(), history, np.zeros(14), np.ones(14)
        )

    def block(self):
        index = torch.arange(12)
        codes = 6 + index % 3
        labels = torch.eye(8)[index % 2]
        return reader.ref.Block(
            torch.randn(12, 14),
            labels,
            codes,
            np.array([str(i // 6) for i in index.tolist()]),
            reader.ref.masses(codes),
        )

    def test_expected_determinism_scope_and_updates(self):
        seed = 367
        with TemporaryDirectory() as dest:
            models = []
            for i, arm in enumerate(("consensus", "plain", "permuted", "consensus")):
                path = Path(dest) / f"{i}.npz"
                marker = {"arm": arm}
                reader.learn(self.panel, seed, arm, path, marker, self.cfg)
                model, record = reader.reload(path, marker, self.cfg)
                reader.prior.audit(model, self.panel, record)
                self.assertFalse(model.training)
                self.assertFalse(any(p.requires_grad for p in model.parameters()))
                with self.assertRaises(ValueError):
                    reader.learn(self.panel, seed, arm, path, marker, self.cfg)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    reader.reload(path, {"arm": "replaced"}, self.cfg)
                models.append(
                    torch.cat([p.detach().flatten() for p in model.parameters()])
                )
            self.assertTrue(torch.equal(models[0], models[-1]))
            self.assertFalse(torch.equal(models[0], models[1]))
            self.assertFalse(torch.equal(models[0], models[2]))

    def test_train_history_excludes_unknown_actors(self):
        tr = replace(self.data, actor=self.data.actor[:-1])
        with TemporaryDirectory() as root, self.assertRaises(ValueError):
            reader.learn(
                replace(self.panel, train=tr),
                101,
                "consensus",
                Path(root) / "skip.npz",
                {},
                self.cfg,
            )

    def test_column_order_and_matched_capacity(self):
        source = {
            name: np.full((8, 2), i, np.float32) for i, name in enumerate(reader.KEYS)
        }
        for arm, names in reader.ARMS.items():
            merged = reader.join(source, arm, 2)
            self.assertEqual(merged.shape, (8, 14))
            for column, key in enumerate(names):
                np.testing.assert_array_equal(
                    merged[:, column * 2 : column * 2 + 2], source[key]
                )
            np.testing.assert_array_equal(
                merged[:, :10], reader.join(source, "plain", 2)[:, :10]
            )
        for bad in [
            source | {"wf12": np.ones((8, 2))},
            source | {"wf12": np.zeros((7, 2), np.float32)},
            source | {"wf16": np.full((8, 2), np.nan, np.float32)},
        ]:
            with self.assertRaises(ValueError):
                reader.join(bad, "consensus", 2)
        with self.assertRaises(ValueError):
            reader.join(
                {k: v for k, v in source.items() if k != "pair24"}, "sixteen", 2
            )

    def test_training_risk_reduces_all_seven_views(self):
        batch = self.data
        joint = torch.randn(12, 8)
        individual = torch.randn(12, 7, 8)
        losses = reader.risk(joint, individual, batch.target, batch.codes, 0.2)
        base = reader.ref.row_loss(joint, batch.target, batch.codes)
        auxiliary = torch.stack(
            [
                reader.ref.row_loss(row, batch.target, batch.codes)
                for row in individual.unbind(1)
            ]
        )
        torch.testing.assert_close(losses, base + 0.2 * auxiliary.mean(0))
        with self.assertRaises(ValueError):
            reader.risk(joint, individual[:, :5], batch.target, batch.codes, 0.2)


class Decision(unittest.TestCase):
    def records(self):
        return {
            method: {
                d: {
                    "listener_ce": {
                        "delta": -0.01,
                        "ci": [-0.03, -0.003],
                        "valid": 10000,
                    },
                    "majority_accuracy": {"delta": 0.001},
                }
                for d in [*reader.DOMAINS, "equal_domain"]
            }
            for method in grading.comparators()
        }

    def test_eligible_and_component_gates(self):
        for method, claim in [
            ("twenty.self", "last_four"),
            ("plain.self", "contrast"),
            ("permuted.self", "contrast"),
            ("aligned.self", "adaptation"),
        ]:
            evidence = self.records()
            self.assertTrue(grading.gates(evidence)[claim])
            evidence[method]["equal_domain"]["listener_ce"]["ci"][1] = 0
            report = grading.gates(evidence)
            self.assertTrue(report["passed"])
            self.assertFalse(report[claim])

    def test_all_principal_controls_required(self):
        for key in grading.RULE["gates"]["upper_ci_below_zero_against"]:
            records = self.records()
            records[key]["equal_domain"]["listener_ce"]["ci"][1] = 0
            report = grading.gates(records)
            for claim in ("passed", "contrast", "last_four", "adaptation"):
                self.assertFalse(report[claim])
        missing = self.records()
        missing.pop("aligned.self")
        with self.assertRaises(ValueError):
            grading.gates(missing)

    def test_direction_strength_and_accuracy_guard(self):
        for metric, value in (("listener_ce", -0.004), ("majority_accuracy", -0.0001)):
            records = self.records()
            records["late.self"]["equal_domain"][metric]["delta"] = value
            self.assertFalse(grading.gates(records)["passed"])
        records = self.records()
        for d in reader.DOMAINS[:2]:
            records["late.self"][d]["listener_ce"].update(delta=0, ci=[-0.02, 0.02])
        self.assertFalse(grading.gates(records)["passed"])
