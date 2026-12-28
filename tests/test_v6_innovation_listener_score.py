import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts import v6_innovation_listener as study
from scripts import v6_innovation_listener_score as score
from scripts.v6_cache import digest


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(study.PLAN.read_bytes())
        self.controls = self.plan["parent"]["controls"]
        self.rows = {
            k: {
                "equal_domain": {
                    "listener_ce": {"delta": -0.02, "ci": [-0.035, -0.001], "valid": 10000}
                }
            }
            for k in self.controls
        }

    def test_requires_every_predeclared_pair(self):
        self.assertTrue(all(score.criteria(self.rows, self.plan).values()))
        for key in self.controls:
            with self.assertRaises(ValueError):
                score.criteria({k: v for k, v in self.rows.items() if k != key}, self.plan)

    def test_upper_bound_is_strict(self):
        for key in self.plan["checks"]["width_controls"] + ["guided_medium232.self"]:
            row = self.rows[key]["equal_domain"]["listener_ce"]
            row["ci"][1] = 0.0
            self.assertFalse(all(score.criteria(self.rows, self.plan).values()))
            row["ci"][1] = -0.001
        row["delta"] = -0.0199999
        self.assertFalse(all(score.criteria(self.rows, self.plan).values()))

    def test_controls_do_not_rescue_a_loss(self):
        for k in ("wide_delta.foreign", "wide_delta.empty", "wide_delta.baseline"):
            self.rows[k]["equal_domain"]["listener_ce"] = {
                "delta": -0.3,
                "ci": [-0.35, -0.25],
                "valid": 10000,
            }
        self.rows["continued_delta.self"]["equal_domain"]["listener_ce"]["delta"] = 0.01
        with self.assertRaises(ValueError):
            score.criteria(self.rows, self.plan)

    def test_forbid_nonfinite_or_partial_intervals(self):
        row = self.rows["wide_delta.foreign"]["equal_domain"]["listener_ce"]
        for value in ({"delta": float("nan")}, {"ci": [-0.035, float("inf")]}, {"valid": 9999}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                rows = self.rows | {
                    "wide_delta.foreign": {"equal_domain": {"listener_ce": row | value}}
                }
                score.criteria(rows, self.plan)

    def test_ordered_rows_and_integrity(self):
        shape = (3, 5, 4, 4, 8)
        history = np.full((4, 4, 8), -1, np.int32)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "scores.npz"
            values = np.zeros(shape, np.float32)
            np.savez(file, logits=values)
            record = {"sha": digest(file), "shape": list(shape)}
            np.testing.assert_array_equal(score.read(file, record, history), values)
            with self.assertRaises(ValueError):
                score.read(file, record, history[:, :3])
            values[1, 1, 3, 1, 0] = 1.0
            np.savez(file, logits=values)
            with self.assertRaises(ValueError):
                score.read(file, record, history)
            with self.assertRaises(ValueError):
                score.read(file, record | {"sha": digest(file)}, history)

    def test_commit_is_unavailable_before_parent_evaluation(self):
        with self.assertRaises((ValueError, FileNotFoundError)):
            score.read(Path("unavailable"), {"sha": "test"}, np.zeros((4, 5, 8), dtype=int))
