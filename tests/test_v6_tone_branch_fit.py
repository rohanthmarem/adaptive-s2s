import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import torch
from test_tone_branch import batch
from test_v6_tone_branch_data import cache

from scripts import v6_tone_branch_fit as fit


class TrainingData(TestCase):
    def setUp(self):
        self.raw = cache()
        self.teacher, self.paths = self.raw[:2]
        y = self.paths["generated"][self.paths["valid"]]
        self.info = {
            "teacher": {"queries": 2, "tokens": 24, "positions_checked": 96, "opportunities": 16},
            "rollouts": {
                "queries": 2,
                "paths": 12,
                "opportunities": 4,
                "altered": 4,
                "empty": int(np.isin(y[:, 0], [30, 31]).sum()),
                "at_cap": int((~np.isin(y, [30, 31]).any(-1)).sum()),
                "generated_tokens": int((y >= 0).sum()),
            },
        }

    def test_all_counts_match_including_invalid_and_blank_paths(self):
        data, stats = fit.training_data(self.info, *self.raw)
        self.assertEqual(len(data.anchor), 2)
        self.assertEqual(stats["quality"]["overall"]["paths"], 12)
        self.assertGreater(stats["quality"]["overall"]["blank"], self.info["rollouts"]["empty"])
        self.assertEqual(stats["teacher"]["eligible"], 16)
        self.assertEqual(stats["rollout"]["eligible"], 4)
        json.dumps(stats, allow_nan=False)

    def test_each_changed_count_refused(self):
        for panel, items in self.info.items():
            for key, count in items.items():
                changed = self.info | {panel: items | {key: count - 1}}
                with self.subTest(key=key), self.assertRaises(ValueError):
                    fit.training_data(changed, *self.raw)

    def test_config_rejects_extra_excluded_specials(self):
        tok = mock.Mock(all_special_ids=[0, 30, 31])
        tok.added_tokens_decoder = {1: mock.Mock(special=True), 2: mock.Mock(special=False)}
        values = {
            "ordinary_exclusions": [0, 1, 30, 31],
            "stops": [30, 31],
            "reserved_start": 30,
            "vocab": 37,
        }
        mask = fit.token_mask(tok, values)
        self.assertEqual(mask.nonzero().flatten().tolist(), list(range(2, 30)))
        for ids in ([0, 30, 31], [0, 1, 2, 30, 31], [1, 30, 31], [0, 1, 30]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                fit.token_mask(tok, values | {"ordinary_exclusions": ids})

    def test_different_declared_population_rejected(self):
        for key, bad in (
            ("steps", 47),
            ("seed", 7),
            ("train_only", False),
            ("validation_selection", True),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                fit.policy(fit.PLAN | {"training": fit.PLAN["training"] | {key: bad}})


class Replay(TestCase):
    def test_both_states_share_initial_and_replay_bit_for_bit(self):
        data = batch()
        models, r = fit.solve(data)
        check, again = fit.solve(data)
        self.assertEqual(r, again)
        self.assertEqual(set(models), {"initial", "branch", "rotated"})
        self.assertEqual(r["parameters"], 16416)
        for key, m in models.items():
            self.assertEqual(fit.audit.model_hash(m), fit.audit.model_hash(check[key]))
        for key in ("branch", "rotated"):
            run = r["arms"][key]
            self.assertEqual(run["start"], r["initial"])
            self.assertEqual(len(run["trace"]), 48)
            self.assertLessEqual(run["max_nll_excess"], 0.0)
            self.assertEqual(run["state"], fit.audit.model_hash(models[key]))
        self.assertEqual(len(r["smoke"]["trace"]), 8)
        self.assertNotEqual(r["initial"], r["arms"]["branch"]["state"])
        self.assertNotEqual(r["arms"]["rotated"]["state"], r["arms"]["branch"]["state"])
        self.assertTrue(torch.equal(data.anchor, batch().anchor))
        json.dumps(r, allow_nan=False)

    def test_no_op_still_keeps_both_runs(self):
        _, r = fit.solve(batch(active=False))
        for arm in r["arms"].values():
            self.assertEqual(arm["accepted"], 0)
            self.assertEqual(arm["state"], r["initial"])

    def test_smoke_mutation_is_detected_before_fit(self):
        def impure(data):
            rec = smoke(data)
            data.chrf[0].add_(1)
            return rec

        smoke = fit.branch.smoke
        with (
            mock.patch.object(fit.branch, "smoke", side_effect=impure),
            mock.patch.object(fit.branch, "fit") as training,
        ):
            with self.assertRaisesRegex(ValueError, "changed"):
                fit.solve(batch())
            training.assert_not_called()

    def test_refuse_infeasible_or_missing_step(self):
        result = fit.branch.smoke(batch())
        fit.accepted(result, 8)
        with self.assertRaises(ValueError):
            fit.accepted(result, 9)
        for fields in ({"nll_excess": 1e-14}, {"scale": math.nan}, {"loss": 1e15}):
            trace = [result["trace"][0] | fields, *result["trace"][1:]]
            with self.assertRaises(ValueError):
                fit.accepted(result | {"trace": trace}, 8)

    def test_replay_is_read_only_and_catches_mutation(self):
        model = fit.branch.ToneBranch()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "branch.pt"
            with self.assertRaises(FileNotFoundError):
                fit.checkpoint(path, model, verify=True)
            out = fit.checkpoint(path, model, verify=False)
            self.assertEqual(out, fit.checkpoint(path, model, verify=True))
            with self.assertRaises(FileExistsError):
                fit.checkpoint(path, model, verify=False)
            state = model.state_dict()
            state["code"] = state["code"] + 1
            torch.save(state, path)
            with self.assertRaises(ValueError):
                fit.checkpoint(path, model, verify=True)

    def test_different_trace_fails_even_with_identical_states(self):
        r = {"runtime": {"seconds": 2.0, "peak_bytes": 1200}, "proof": {"steps": [1, 2]}}
        fit.compare(r, {"proof": {"steps": [1, 2]}})
        with self.assertRaises(ValueError):
            fit.compare(r, {"proof": {"steps": [2, 1]}})
