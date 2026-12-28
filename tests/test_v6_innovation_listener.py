import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import v6_innovation_listener as study
from scripts import v6_reference_fit as fit
from scripts import v6_reference_score as ref


class ListenerParityTests(unittest.TestCase):
    def test_import_paths_resolve_against_the_committed_study(self):
        target = Path(study.bank.__file__).resolve()
        self.assertEqual(study.sha(target), study.digest(target))
        self.assertEqual(study.sha(target.relative_to(Path.cwd())), study.digest(target))
        with self.assertRaises(ValueError):
            study.sha(Path.cwd().parent / "scripts/v6_innovation_bank.py")

    def setUp(self):
        self.rng = np.random.default_rng(82)
        self.features = self.rng.normal(size=(5, 1280)).astype("f4")
        self.anchor = np.hstack([self.features[:, :320], self.features[:, 640:960]])
        self.history = np.full((4, 5, 8), -1, np.int64)
        self.history[:, 2, 0] = 0
        self.history[:, 3, 0] = 1
        self.history[:, 4, :2] = [0, 2]

    def test_anchor_must_match_both_moments_and_row_order(self):
        x = self.features
        self.assertIs(study.checked(x, self.anchor), x)
        for bad in [x[1:], x[::-1], x.astype("f8"), x[:, :640], x.reshape(-1), x[:, ::-1]]:
            with self.assertRaises(ValueError):
                study.checked(bad, self.anchor)
        for k in (0, 640):
            bad = x.copy()
            bad[1, k] = np.nextafter(bad[1, k], np.float32(2))
            with self.assertRaises(ValueError):
                study.checked(bad, self.anchor)
        x[2, -1] = np.nan
        with self.assertRaises(ValueError):
            study.checked(x, self.anchor)

    def test_all_arms_only_and_separate_training_paths(self):
        paths = set()
        for arm in study.job.ARMS:
            for seed in fit.CFG["seeds"]:
                for kind in fit.CFG["network"]:
                    path, meta = study.case(arm, seed, kind, {"arm": arm})
                    self.assertEqual(meta, {"arm": arm, "seed": seed, "network": kind})
                    paths.add(path)
        self.assertEqual(len(paths), 24)
        for arm, seed, kind in [
            ("wide", 81237, "relative"),
            ("continued_level", 1, "relative"),
            ("wide_delta", 81237, "last"),
        ]:
            with self.assertRaises(ValueError):
                study.case(arm, seed, kind, {"arm": arm})
        with self.assertRaises(ValueError):
            study.case("wide_level", 81237, "relative", {"arm": "wide_delta"})

    def test_orders_conditions_and_logits_match_prior_exactly(self):
        torch.manual_seed(515)
        nets = {
            name: fit.Fitted(
                np.zeros(1280, np.float32),
                np.ones(1280, np.float32),
                fit.create(1280, name).eval(),
                {"inverse_temperature": 1.35},
            )
            for name in fit.CFG["network"]
        }
        foreign = self.history.copy()
        foreign[:, 2, 0] = 1
        foreign[:, 3, 0] = 0
        part = {"self": self.history, "foreign": foreign}
        values = study.apply_heads(nets, self.features, part)
        stats = {k: [v.stats] * 3 for k, v in nets.items()}
        with (
            patch.object(fit, "restore", side_effect=lambda path, meta, name: nets[name]),
            patch.object(fit, "receipt", return_value={}),
        ):
            prior = ref.compute(
                self.features, part, "guided_medium232", {"inputs": {}, "heads": stats}
            )
        self.assertEqual(values.shape, (5, 4, 5, 8))
        np.testing.assert_array_equal(prior, np.stack([values] * 3))
        self.assertFalse(np.array_equal(values[1], values[2]))

    def test_held_vectors_require_all_heads_before_any_reference_read(self):
        with (
            tempfile.TemporaryDirectory() as t,
            patch.object(study, "FIT", Path(t) / "missing.json"),
            patch.object(study.src, "read", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "selection"),
        ):
            study.vectors("wide_delta", "cremad", True)

    def test_cache_damage_cannot_be_replaced_or_read(self):
        with (
            tempfile.TemporaryDirectory() as t,
            patch.object(study, "ROOT", Path(t)),
            patch.object(study.src, "read", return_value=self.anchor),
            patch.object(study, "signature", return_value={"v": 1}),
            patch.object(study, "prior_sha", return_value="synthetic"),
        ):
            path = study.path_for("continued_level", "development")
            study.save(path, {"v": 1}, {"values": self.features})
            np.testing.assert_array_equal(
                study.vectors("continued_level", "development", False), self.features
            )
            path.write_bytes(b"incomplete")
            for build in (False, True):
                with self.assertRaises(ValueError):
                    study.vectors("continued_level", "development", build)
            self.assertEqual(path.read_bytes(), b"incomplete")

    def test_no_change_to_selected_training_artifacts(self):
        with tempfile.TemporaryDirectory() as t, patch.object(study, "FIT", Path(t) / "dev.json"):
            study.FIT.touch()
            with self.assertRaises(ValueError):
                study.calibrate("wide_delta", True)
