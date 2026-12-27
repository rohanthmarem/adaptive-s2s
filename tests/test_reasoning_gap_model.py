import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_gap_data import ACTIONS
from reasoning_gap_model import (
    ARMS,
    FITS,
    TRAINING,
    Moments,
    blocks,
    choices,
    choose,
    predict,
    required,
)


class ModelTests(unittest.TestCase):
    def test_equal_team_weight_ridge_against_explicit_standardization(self):
        rng = np.random.default_rng(14)
        x = rng.normal(size=(26, 5))
        x[:, 2] = 23
        y = rng.uniform(size=(26, 2))
        m = Moments.empty((3, 2), 2)
        m.add((x[:7, :3], x[:7, 3:]), y[:7], 1 / 7)
        m.add((x[7:, :3], x[7:, 3:]), y[7:], 1 / 19)
        predicted = predict((x,), m.fit())
        weights = np.repeat([0.5 / 7, 0.5 / 19], [7, 19])
        centered = x - weights @ x
        scale = np.sqrt(
            np.maximum(weights @ (centered**2), 1e-8) * np.array([3, 3, 3, 2, 2])
        )
        norm = centered / scale
        coef = np.linalg.solve(
            norm.T @ (norm * weights[:, None]) + np.eye(5) * TRAINING["ridge"],
            norm.T @ (y * weights[:, None]),
        )
        np.testing.assert_allclose(predicted, norm @ coef + weights @ y, atol=1e-7)

    def test_excluded_team_targets_cannot_change_own_cue(self):
        rng = np.random.default_rng(993)
        x = rng.normal(size=(16, 4))
        y = rng.uniform(size=(16, 1))
        fold, train = Moments.empty((4,), 1), Moments.empty((4,), 1)
        train.add((x[:8],), y[:8], 0.125)
        expected = predict((x[8:],), train.fit())
        fold.add((x[8:],), 1 - y[8:], 0.125)
        train.add((x[8:],), 1 - y[8:], 0.125)
        np.testing.assert_allclose(predict((x[8:],), train.fit(fold)), expected)
        self.assertFalse(np.allclose(predict((x[8:],), train.fit()), expected))

    def test_cost_gain_crossing_and_tie(self):
        y = np.zeros((1, len(ACTIONS) * 2))
        y[0, 0] = 1
        y[0, len(ACTIONS)] = 0.5
        cost = choose(y, [1, 2, 4])
        self.assertEqual(cost.tolist(), [[11, 7, 7]])

    def test_predictions_ignore_future_silence_and_metadata(self):
        rng = np.random.default_rng(18)
        values = {
            k: rng.normal(size=(5, 4))
            for k in ("raw", "vad", "small", "large", "v5", "past", "shift")
        }
        values["gamma_int8"] = values["small"].copy()
        models = {"cue": rng.normal(size=(5, 1))}
        cue = rng.normal(size=(5, 1))
        for arm in FITS:
            width = 1 + sum(block.shape[1] for block in blocks(values, arm, cue))
            models[arm] = rng.normal(size=(width, len(ACTIONS) * 2))
            self.assertFalse(set(required(arm)) & {"stops", "limits", "ticks"})
        predictions = choices(values | {"limits": np.zeros(5)}, models)
        other = choices(
            values | {"limits": np.full(5, 900), "ticks": np.zeros(5)}, models
        )
        self.assertEqual(tuple(predictions), ARMS)
        for name, table in predictions.items():
            np.testing.assert_array_equal(other[name], table)
        for name in ("gamma_int8", "gamma_int8_cue"):
            np.testing.assert_array_equal(
                predictions[name], predictions[name.replace("gamma_int8", "small")]
            )
