import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from test_v6_contrast import language_model, panel

from scripts import v6_assignment_gpu as trial


def fixture(root):
    config = json.loads(Path("experiments/encoder_v6/assignment_plan.json").read_bytes())
    plan, meta = panel(root)
    for key in ("arms", "studies", "study_seeds"):
        plan[key] = config[key]
    for key in ("weighted", "permutation"):
        plan["training"][key] = config["training"][key]
    plan["training"]["group_batch"] = 2
    return plan, meta


class TrainingTests(unittest.TestCase):
    def test_permutation_only_changes_intended_features_and_never_switches_text(self):
        x = torch.arange(80).reshape(10, 1, 8)
        groups = torch.tensor([10, 5, 5, 6, 10, 10, 6, 5, 6, 6])
        backup = x.clone()
        order = trial.original.permutation(groups, 77821)
        changed = trial.augment(x, groups, "permute", 77821)
        self.assertFalse(torch.equal(x, changed))
        torch.testing.assert_close(changed[:, :, :4], x[order, :, :4])
        torch.testing.assert_close(changed[:, :, 4:], x[:, :, 4:])
        torch.testing.assert_close(x[order], trial.augment(x, groups, "shuffled", 77821))
        torch.testing.assert_close(x, trial.augment(x, groups, "joint", 77821))
        torch.testing.assert_close(groups[order], groups)
        torch.testing.assert_close(x, backup)
        with self.assertRaises(ValueError):
            trial.augment(x, groups, "oops", 7)

    def test_microbatches_require_same_text_prompts_and_script_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan, meta = fixture(root)
            rows = trial.prior.load(root, meta, "a", "train", plan)
            for key in ("audio", "text"):
                bad = rows | {key: rows[key].clone()}
                bad[key][1, -1] += 1
                with self.assertRaisesRegex(ValueError, "same"):
                    trial.validate_groups(bad)
            trial.validate_groups(rows)

    def test_same_seed_repeats_only_the_same_bridge(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan, meta = fixture(root)
            lm = language_model()
            train, dev = [trial.prior.load(root, meta, "a", p, plan) for p in ("train", "dev")]

            def fit(arm, study):
                table = trial.prior.vocabulary(root, meta, "a", plan, arm)
                model, val, record = trial.fit(
                    lm, train, dev, plan, arm, table, meta["stops"], study
                )
                self.assertEqual(record["seed"], plan["study_seeds"][study])
                self.assertEqual(record["epoch"], 1 + np.argmin(val.mean(1, dtype=np.float64)))
                self.assertEqual(record["assignment_pairs"], 3)
                return torch.cat([p.flatten().detach() for p in model.parameters()])

            first = fit("joint", "first")
            self.assertTrue(torch.equal(first, fit("joint", "first")))
            self.assertFalse(torch.equal(first, fit("joint", "second")))
            self.assertFalse(torch.equal(first, fit("base", "first")))

    def test_two_reader_policy_exports_selected_models_and_no_held_truth(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan, meta = fixture(root)
            out = root / "results"
            out.mkdir()
            lm = language_model()
            records = trial.experiment(lm, plan, meta, root, out, "third")
            self.assertEqual(len(records), 14)
            self.assertEqual(len(list(out.iterdir())), 28)
            for k, record in records.items():
                self.assertNotEqual(record["source"], record["target"])
                self.assertEqual(record["seed"], 11213)
                self.assertEqual(record["lambda"], 0 if record["arm"] == "base" else 0.25)
                self.assertTrue((out / f"{k}.pt").exists())
                with np.load(out / f"{k}.npz", allow_pickle=False) as values:
                    self.assertEqual(set(values), {"generated", "lengths", "validation", "logp"})
                    self.assertEqual(values["validation"].shape, (2, 6))
                    self.assertEqual(values["generated"].shape, (6, 3))
            self.assertFalse(any(p.grad is not None for p in lm.parameters()))
