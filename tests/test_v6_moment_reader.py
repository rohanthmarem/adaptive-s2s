import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts import v6_moment_reader as reader
from scripts import v6_moment_score as grading


class Checkpoints(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.bank = reader.ma.MomentBank(
            np.random.default_rng(190).normal(size=(60, 192)).astype(np.float16),
            np.tile(np.arange(1, 5), 6),
            92007,
        )
        self.mask = np.arange(24) % 2 == 0
        self.data = self.block()
        self.cfg = reader.CFG | {
            "rank": 192,
            "hidden": 7,
            "fusion": 6,
            "batch": 12,
            "epochs": 2,
        }
        history = np.full((2, 12, reader.ref.HISTORY), -1, np.int32)
        self.panel = reader.ref.Data(
            self.data, self.block(), history, np.zeros(960), np.ones(960)
        )

    def block(self):
        index = torch.arange(12)
        codes = 6 + index % 3
        labels = torch.eye(8)[index % 2]
        return reader.ref.Block(
            torch.randn(12, 960),
            labels,
            codes,
            np.array([str(i // 6) for i in index.tolist()]),
            reader.ref.masses(codes),
        )

    def test_flipped_data_and_swap_checks(self):
        for mask in [
            self.mask[:-1],
            self.mask.astype(np.int32),
            np.ones_like(self.mask),
        ]:
            with self.assertRaises(ValueError):
                reader.partition(self.bank, mask)
        pool, val = reader.partition(self.bank, self.mask)
        np.testing.assert_array_equal(pool.numpy(), np.arange(0, 24, 2))
        np.testing.assert_array_equal(val.numpy(), np.arange(1, 24, 2))

    def test_checkpoint_determinism_and_independent_calibrations(self):
        with TemporaryDirectory() as dest:
            models = []
            for i, arm in enumerate([*reader.ARMS, "ordered"]):
                path = Path(dest) / f"{i}.npz"
                meta = {"arm": arm}
                reader.learn(
                    self.panel, self.bank, self.mask, 367, path, meta, self.cfg
                )
                net, record = reader.reload(path, meta, self.cfg)
                self.assertFalse(net.training)
                self.assertTrue(all(not p.requires_grad for p in net.parameters()))
                reader.audit(net, self.panel, self.bank, self.mask, record, self.cfg)
                with self.assertRaises(ValueError):
                    reader.learn(
                        self.panel, self.bank, self.mask, 367, path, meta, self.cfg
                    )
                with self.assertRaises(ValueError):
                    reader.reload(path, {"arm": "other"}, self.cfg)
                with self.assertRaises(ValueError):
                    reader.audit(
                        net, self.panel, self.bank, ~self.mask, record, self.cfg
                    )
                models.append(
                    torch.cat([p.detach().flatten() for p in net.parameters()])
                )
            self.assertTrue(torch.equal(models[0], models[-1]))
            for other in models[1:-1]:
                self.assertEqual(models[0].shape, other.shape)
                self.assertFalse(torch.equal(models[0], other))

    def test_one_invalid_value_invalidates_checkpoint(self):
        with TemporaryDirectory() as dest:
            path = Path(dest) / "frozen.npz"
            meta = {"arm": "ordered"}
            reader.learn(self.panel, self.bank, self.mask, 367, path, meta, self.cfg)
            with np.load(path, allow_pickle=False) as packet:
                contents = dict(packet)
            for key, value in [
                ("inverse_temperature", np.array(3.2)),
                ("trace", np.array([0.5])),
                ("score", np.array(16.0)),
                ("attention.0.weight", np.ones((64, 192), np.float32)),
            ]:
                reader.save(path, meta, contents | {key: value})
                with self.assertRaises(ValueError):
                    reader.reload(path, meta, self.cfg)

    def test_frozen_history_only_and_forced_repetition(self):
        data = self.panel.dev
        h = self.panel.history.copy()
        h[1, 1:, 0] = np.arange(11)
        assigned = reader.network("ordered", self.cfg).eval()
        _, val = reader.partition(self.bank, self.mask)
        bound = assigned.bind(self.bank, val, data.x, 6)
        empty = reader.prior.estimate(bound, data.x, {"self": h, "foreign": h}, 1.0)
        self.assertEqual(set(empty), set(reader.CFG["names"]))
        self.assertTrue(np.array_equal(empty["self"][0], empty["empty"][0]))
        self.assertFalse(np.array_equal(empty["self"][1], empty["empty"][1]))

    def test_locked_design_and_invalid_trial(self):
        for arm, index, seed in [
            ("other", 0, 81237),
            ("content", True, 81237),
            ("permuted", 0, 0),
        ]:
            with self.assertRaises(ValueError):
                reader.case(arm, index, seed, {})
        path, meta = reader.case("uniform", 1, 81239, {"a": 2})
        self.assertEqual(path.name, "uniform.1.81239.npz")
        self.assertEqual(meta["power"], 0.25)
        self.assertEqual(meta["a"], 2)

    def test_training_risk_reduces_all_six_views(self):
        batch = self.data
        joint = torch.randn(12, 8)
        individual = torch.randn(12, 6, 8)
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

    def test_interpretation_requires_specific_controls(self):
        for key, weighting, time in [
            ("uniform.self", False, False),
            ("permuted.self", True, False),
            ("content.self", True, False),
            ("wide.self", True, True),
        ]:
            cases = self.records()
            cases[key]["equal_domain"]["listener_ce"]["ci"][1] = 0
            result = grading.gates(cases)
            self.assertTrue(result["passed"])
            self.assertEqual(result["weighting"], weighting)
            self.assertEqual(result["chronology"], time)
            self.assertFalse(result["promotion"])

    def test_all_principal_controls_required(self):
        for key in grading.RULE["gates"]["upper_ci_below_zero_against"]:
            records = self.records()
            records[key]["equal_domain"]["listener_ce"]["ci"][1] = 0
            report = grading.gates(records)
            for claim in ("passed", "weighting", "chronology"):
                self.assertFalse(report[claim])
        missing = self.records()
        missing.pop("uniform.self")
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
