import copy
import unittest

import numpy as np

from scripts import v6_grounded_report as r


class Proof(unittest.TestCase):
    def sample(self):
        return {arm: np.zeros((count, 512), np.float32) for arm, count in r.ARMS.items()}

    def test_blind_shapes(self):
        scores = self.sample()
        r.validate(scores)
        self.assertEqual(len(scores), 9)
        for value in (
            np.ones((3, 512)),
            np.ones((1, 512), np.float32),
            np.full((3, 512), np.inf, np.float32),
        ):
            with self.assertRaises(ValueError):
                r.validate(scores | {"attention": value})
        with self.assertRaises(ValueError):
            r.validate(scores | {"target": np.zeros(512)})
        del scores["mean"]
        with self.assertRaises(ValueError):
            r.validate(scores)

    def test_counterfactual_identities(self):
        ids = np.array([[1, 2], [1, 3], [1, 2], [1, 4], [1, 1]], np.int64)
        v = ids[[1, 1, 1, 3, 4]]
        self.assertEqual(r.same_prompt(ids, v), [1, 3, 4])
        with self.assertRaises(ValueError):
            r.same_prompt(ids, v[:2])

    def test_no_change_on_missing_cues(self):
        scores = self.sample()
        ids = np.arange(512)[:, None]
        removed = ids.copy()
        removed[64:] += 12
        r.unchanged(scores, ids, removed, removed)
        for value in ("no_cue", "swapped"):
            changed = copy.deepcopy(scores)
            changed[value][1, 2] = 1
            with self.assertRaises(ValueError):
                r.unchanged(changed, ids, removed, removed)
        with self.assertRaises(ValueError):
            r.unchanged(scores, ids, ids, removed)

    def test_all_epochs_and_seed_binding(self):
        def row(arm, seed):
            return {
                "pooling": "mean" if arm == "mean" else "attention",
                "seed": seed,
                "reload_exact": True,
                "max_grad_norm": 7.0,
                "steps": 768,
                "epochs": [
                    {"epoch": i + 1, "mean_loss": 0.75, "max_grad_norm": 7.0, "steps": 64}
                    for i in range(12)
                ],
            }

        report = {arm: [row(arm, s) for s in r.SEEDS] for arm in ("attention", "mean", "shuffled")}
        r.training(report)
        for k, val in (
            ("max_grad_norm", 6.0),
            ("steps", 767),
            ("seed", 3),
            ("pooling", "mean"),
            ("reload_exact", 0),
        ):
            bad = copy.deepcopy(report)
            bad["shuffled"][1][k] = val
            with self.assertRaises(ValueError):
                r.training(bad)
        for k, val in (("mean_loss", float("nan")), ("epoch", 8), ("steps", 63)):
            bad = copy.deepcopy(report)
            bad["mean"][2]["epochs"][4][k] = val
            with self.assertRaises(ValueError):
                r.training(bad)
