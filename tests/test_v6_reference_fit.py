import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from scripts import v6_reference_fit as train


def example():
    rng = np.random.default_rng(87)
    codes = np.repeat([6, 7, 8], 24)
    labels = np.tile(np.arange(6), 12)
    actors = np.arange(len(codes)) // 6
    mask = actors % 4 != 3
    vectors = np.column_stack(
        (np.eye(6)[labels], rng.normal(size=(len(mask), 2)), np.ones(len(mask)))
    ).astype("f")
    dev = train.schedules(codes[~mask], actors[~mask], [4, 3])
    return vectors, {
        "train": mask,
        "classes": codes,
        "votes": np.eye(8)[labels],
        "actor": actors,
        "history": dev,
    }


class ReferenceStudy(unittest.TestCase):
    def test_different_domains_with_equal_group_names_stay_separate(self):
        _, d = example()
        h = train.schedules(d["classes"], d["actor"] % 4, [14, 15])
        self.assertEqual(h.shape, (2, 72, 8))
        self.assertFalse(np.array_equal(h[0], h[1]))
        for draw in h:
            at, pos = np.where(draw >= 0)
            prev = draw[at, pos]
            self.assertTrue(np.array_equal(d["actor"][at], d["actor"][prev]))
            self.assertFalse(np.any(at == prev))
            self.assertEqual(np.count_nonzero(draw[:, 0] == -1), 12)
            self.assertEqual(len(at), 12 * 15)

    def test_no_cross_split_standardization(self):
        x, d = example()
        z = train.prepare(x, d)
        x[~d["train"]] += 1000
        b = train.prepare(x, d)
        np.testing.assert_array_equal(z.mean, b.mean)
        np.testing.assert_array_equal(z.std, b.std)
        np.testing.assert_array_equal(z.train.x, b.train.x)
        self.assertEqual(float(b.dev.x[:, :-1].min()), 6)
        self.assertTrue(np.all(np.isfinite(z.dev.x.numpy())))
        self.assertEqual(float(z.train.x[:, -1].abs().max()), 0)
        self.assertAlmostEqual(float(z.std[-1]), 1e-5)

    def test_speaker_leakage_and_noncausal_inputs(self):
        x, d = example()
        d["actor"][18] = 0
        with self.assertRaises(ValueError):
            train.prepare(x, d)
        x, d = example()
        d["history"][0, 0, 0] = 6
        with self.assertRaises(ValueError):
            train.prepare(x, d)
        x, d = example()
        d["history"][0, 0, 0] = 0
        with self.assertRaises(ValueError):
            train.prepare(x, d)

    def test_soft_targets_respect_hidden_support(self):
        z = torch.zeros(3, 8, requires_grad=True)
        y = torch.eye(8)[[4, 4, 4]]
        codes = torch.tensor([6, 7, 8])
        losses = train.row_loss(z, y, codes)
        np.testing.assert_allclose(losses.detach().numpy(), np.log([6, 4, 8]), rtol=1e-6)
        losses.sum().backward()
        self.assertEqual(float(z.grad[0, 7]), 0)
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertAlmostEqual(float(z.grad[1, 4]), float(z.grad[1, 6]))
        y[1] = torch.eye(8)[6]
        with self.assertRaises(ValueError):
            train.row_loss(z, y, codes)

    def test_subject_average_and_calibration_use_equal_domain_mass(self):
        codes = torch.tensor([6, 6, 6, 7, 8, 8])
        np.testing.assert_allclose(
            train.masses(codes).numpy(), [1 / 9, 1 / 9, 1 / 9, 1 / 3, 1 / 6, 1 / 6], rtol=1e-6
        )
        x, d = example()
        block = train.prepare(x, d).dev
        excellent = block.target.repeat(2, 1, 1)
        self.assertAlmostEqual(train.scale(excellent, block)[0], 3)
        self.assertAlmostEqual(train.scale(-excellent, block)[0], 0.25)
        self.assertAlmostEqual(train.scale(excellent * 0, block)[0], 0.25)

    def test_stress_and_missing_inputs_do_not_read_target(self):
        x, d = example()
        b = train.prepare(x, d).train
        hist = train.schedules(b.codes.numpy(), b.actor, [45])[0]
        invisible = train.augment(b.x, hist, np.zeros(len(hist)))
        np.testing.assert_array_equal(invisible, torch.zeros_like(b.x))
        stress = train.augment(b.x, hist, np.full(len(hist), 0.25))
        np.testing.assert_allclose(stress, 0.8 * b.x, rtol=1e-6, atol=1e-7)
        untouched = train.augment(b.x, hist, np.full(len(hist), 0.9))
        np.testing.assert_allclose(
            untouched, train.features.reference(b.x.numpy(), hist), rtol=1e-6
        )

    def test_reproducible_fit_round_trip_and_tamper(self):
        x, d = example()
        z = train.prepare(x, d)
        tiny = {"epochs": 4, "hidden": 16, "batch": 12}
        with patch.dict(train.CFG, tiny), TemporaryDirectory() as root:
            paths = [Path(root) / f"model_{i}.npz" for i in range(2)]
            for p in paths:
                train.learn(z, "relative", 128, p, {"identity": 1})
            trial = train.restore(paths[0], {"identity": 1}, "relative")
            second = train.restore(paths[1], {"identity": 1}, "relative")
            for field in ("epoch", "uncalibrated_ce", "selected_ce", "inverse_temperature"):
                self.assertEqual(trial.stats[field], second.stats[field])
            self.assertEqual(
                trial.stats["epoch"], 1 + int(np.argmin(trial.stats["uncalibrated_ce"]))
            )
            self.assertLessEqual(
                trial.stats["selected_ce"], min(trial.stats["uncalibrated_ce"]) + 1e-6
            )
            self.assertTrue(
                torch.equal(
                    train.predict(trial, x[:6], d["history"][0, :6]),
                    train.predict(second, x[:6], d["history"][0, :6]),
                )
            )
            with self.assertRaises(ValueError):
                train.restore(paths[0], {"identity": 2}, "relative")
            paths[0].write_bytes(paths[0].read_bytes() + b"extra")
            with self.assertRaises(ValueError):
                train.restore(paths[0], {"identity": 1}, "relative")
