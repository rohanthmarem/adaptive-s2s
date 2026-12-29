import json
import math
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from inkling_duplex.grounded import Grounded
from scripts import v6_grounded_fit as worker


SEEDS = (296311, 296312, 296313)
ARMS = ("attention", "mean", "shuffled")


def examples(n=6):
    rng = torch.Generator().manual_seed(750)
    hidden = torch.randn(n, 5, 1024, generator=rng).half()
    features = {
        "cue": torch.arange(n) % 3,
        "lengths": torch.full((n,), 5),
        "hidden": hidden,
        "current": torch.tensor([[False, False, False, True, True]]).expand(n, -1),
        "prior": torch.tensor([[True, True, False, False, False]]).expand(n, -1),
    }
    target = torch.arange(n) % 2 == 0
    return features, target, target.roll(3)


def states():
    return {
        arm: [Grounded(seed=s, pooling="mean" if arm == "mean" else "attention").export()
              for s in SEEDS]
        for arm in ARMS
    }


def independent(features, labels, seed, pooling):
    reader = Grounded(seed=seed, pooling=pooling)
    optimizer = torch.optim.AdamW(reader.parameters(), lr=0.002, weight_decay=0.01, foreach=False)
    rng = torch.Generator().manual_seed(seed + 10000)
    history = []
    for _ in range(2):
        order = torch.randperm(len(labels), generator=rng)
        norms, totals = [], []
        for indices in order.split(64):
            optimizer.zero_grad(set_to_none=True)
            logits = reader(**{name: x[indices] for name, x in features.items()})
            loss = F.binary_cross_entropy_with_logits(logits, labels[indices].float())
            totals.append(len(indices) * float(loss.detach()))
            loss.backward()
            norms.append(math.sqrt(sum(float(p.grad.double().square().sum()) for p in reader.parameters())))
            torch.nn.utils.clip_grad_norm_(reader.parameters(), 1, foreach=False)
            optimizer.step()
        history.append((math.fsum(totals) / len(labels), max(norms)))
    return reader.export(), history


class GroundedFitTests(unittest.TestCase):
    def test_fixed_recipe_seeds_independent_checkpoints_and_json_receipts(self):
        self.assertEqual(worker.SEEDS, SEEDS)
        self.assertEqual(worker.ARMS, ARMS)
        with torch.inference_mode():
            data = examples()
        snapshot = {k: v.clone() for k, v in data[0].items()}
        rng = torch.random.get_rng_state()
        trained, report = worker.fit(*data)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        self.assertTrue(all(torch.equal(snapshot[k], v) for k, v in data[0].items()))
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(tuple(trained), ARMS)
        self.assertEqual(tuple(report), ARMS)
        devices = worker.restore(trained, torch.device("cpu"))
        for arm in ARMS:
            self.assertEqual([item["seed"] for item in report[arm]], list(SEEDS))
            self.assertIsInstance(trained[arm], list)
            self.assertEqual(len(trained[arm]), 3)
            for model, state, receipt in zip(devices[arm], trained[arm], report[arm], strict=True):
                self.assertFalse(model.training)
                self.assertTrue(all(not p.requires_grad for p in model.parameters()))
                self.assertEqual(model.pooling, "mean" if arm == "mean" else "attention")
                self.assertEqual(receipt["pooling"], model.pooling)
                self.assertIs(receipt["reload_exact"], True)
                self.assertEqual(receipt["steps"], 12)
                self.assertEqual(len(receipt["epochs"]), 12)
                self.assertEqual(receipt["max_grad_norm"], max(e["max_grad_norm"] for e in receipt["epochs"]))
                for i, epoch in enumerate(receipt["epochs"], 1):
                    self.assertEqual((epoch["epoch"], epoch["steps"]), (i, 1))
                    self.assertGreaterEqual(epoch["mean_loss"], 0)
                for key, tensor in state.items():
                    self.assertEqual(tensor.device.type, "cpu")
                    self.assertEqual(tensor.dtype, torch.float32)
                    self.assertFalse(tensor.requires_grad)
                    self.assertTrue(torch.equal(model.state_dict()[key], tensor))
                    self.assertNotEqual(model.state_dict()[key].data_ptr(), tensor.data_ptr())
        self.assertFalse(torch.equal(trained["shuffled"][0]["mix"], trained["attention"][0]["mix"]))

    def test_matched_orders_partial_batches_raw_norms_and_arm_specific_labels(self):
        data, target, shuffled = examples(67)
        data["hidden"].requires_grad_()
        seed = SEEDS[1]
        with patch.object(worker, "SEEDS", (seed,)), patch.object(worker, "EPOCHS", 2):
            trained, report = worker.fit(data, target, shuffled)
        self.assertIsNone(data["hidden"].grad)
        for arm in ARMS:
            expected, trace = independent(
                data, shuffled if arm == "shuffled" else target,
                seed, "mean" if arm == "mean" else "attention",
            )
            self.assertEqual(report[arm][0]["steps"], 4)
            self.assertGreater(report[arm][0]["max_grad_norm"], 1)
            for epoch, (mean, peak) in zip(report[arm][0]["epochs"], trace, strict=True):
                self.assertEqual(epoch["steps"], 2)
                self.assertAlmostEqual(epoch["mean_loss"], mean, places=6)
                self.assertTrue(math.isclose(epoch["max_grad_norm"], peak, rel_tol=1e-5))
            for name, value in expected.items():
                self.assertTrue(torch.equal(value, trained[arm][0][name]), (arm, name))

    def test_prediction_preserves_seed_and_row_order_and_never_crosses_batch_limit(self):
        data, _, _ = examples(67)
        models = worker.restore(states(), "cpu")
        sizes = []
        for arm in ARMS:
            for model in models[arm]:
                model.register_forward_hook(lambda m, args, out: sizes.append(len(out)))
        scores = worker.predict(models, data)
        self.assertEqual(sorted(sizes), [3] * 9 + [64] * 9)
        self.assertEqual(tuple(scores), ARMS)
        for arm in ARMS:
            result = scores[arm]
            self.assertEqual(result.device.type, "cpu")
            self.assertEqual(result.dtype, torch.float32)
            self.assertEqual(result.shape, (3, 67))
            self.assertFalse(result.requires_grad)
            for i, seed in enumerate(SEEDS):
                model = Grounded(seed=seed, pooling="mean" if arm == "mean" else "attention")
                torch.testing.assert_close(result[i], model(**data), rtol=1e-5, atol=3e-6)

    def test_rejects_side_information_mismatch_and_nonfinite_inputs(self):
        data, target, shuffled = examples()
        bad = data["hidden"].clone()
        bad[0, 0, 0] = float("nan")
        for changed, y, permutation in (
            (data | {"permission": target}, target, shuffled),
            (data | {"hidden": bad}, target, shuffled),
            (data | {"prior": data["current"]}, target, shuffled),
            (data | {"hidden": data["hidden"].float()}, target, shuffled),
            (data, target.float(), shuffled),
            (data, target, shuffled.long()),
            (data, target[:, None], shuffled),
            (data, target, shuffled[:-1]),
        ):
            with self.assertRaises(ValueError):
                worker.fit(changed, y, permutation)
        models = worker.restore(states(), "cpu")
        with self.assertRaises(ValueError):
            worker.predict(models, data | {"target": target})
        with self.assertRaises(ValueError):
            worker.predict(models, {k: x[:0] for k, x in data.items()})
        long = {k: x for k, x in data.items()}
        for k in ("hidden", "current", "prior"):
            long[k] = torch.cat([long[k], torch.zeros_like(long[k][:, :1]).expand(
                -1, 188, *long[k].shape[2:]
            )], dim=1)
        with self.assertRaises(ValueError):
            worker.predict(models, long)

    def test_restore_and_predict_fail_closed_on_corrupted_or_unfrozen_arms(self):
        saved = states()
        for bad in (
            saved | {"extra": []},
            saved | {"mean": saved["mean"][:2]},
            {k: v for k, v in saved.items() if k != "shuffled"},
        ):
            with self.assertRaises(ValueError):
                worker.restore(bad, "cpu")
        models = worker.restore(saved, "cpu")
        saved["shuffled"][1]["bias"][1] = float("inf")
        with self.assertRaises(ValueError):
            worker.restore(saved, "cpu")
        data = examples()[0]
        with self.assertRaises(ValueError):
            worker.predict(models | {"mean": models["attention"]}, data)
        models["shuffled"][0].train()
        with self.assertRaises(ValueError):
            worker.predict(models, data)
        models["shuffled"][0].eval().requires_grad_(True)
        with self.assertRaises(ValueError):
            worker.predict(models, data)

    def test_nonfinite_optimizer_step_is_rejected(self):
        def corrupt(optimizer):
            with torch.no_grad():
                optimizer.param_groups[0]["params"][0].fill_(float("inf"))

        with patch.object(torch.optim.AdamW, "step", corrupt), self.assertRaises(FloatingPointError):
            worker.fit(*examples())
