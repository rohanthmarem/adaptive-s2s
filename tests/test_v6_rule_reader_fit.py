import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from inkling_duplex.rule_reader import RuleReader
from scripts import v6_rule_reader_fit as worker


SEEDS = (296311, 296312, 296313)
ARMS = ("reader", "shuffled")


def examples(n):
    rng = torch.Generator().manual_seed(155)
    embedding = torch.randn(41, 1024, generator=rng).mul_(0.01).half()
    ids = torch.randint(0, len(embedding), (n, 7), generator=rng)
    ids[::2, -1] = -1
    fields = {
        "cue": torch.arange(n) % 3,
        "current": torch.tensor([[0, 0, 0, 0, 1, 1, 0]], dtype=torch.bool).repeat(n, 1),
        "ids": ids,
        "prior": torch.tensor([[1, 1, 1, 0, 0, 0, 0]], dtype=torch.bool).repeat(n, 1),
    }
    target = torch.arange(n) % 2 == 0
    shuffled = target.clone()
    shuffled[:4] = ~target[:4]
    return embedding, fields, target, shuffled


def initial_states():
    return {
        arm: [RuleReader(seed=seed + 7 * i).export() for seed in SEEDS]
        for i, arm in enumerate(ARMS)
    }


def independent(embedding, fields, labels, seed):
    model = RuleReader(seed=seed).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01, foreach=False)
    rng = torch.Generator().manual_seed(seed + 10000)
    trace = []
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 20000)
        for _ in range(2):
            order = torch.randperm(len(labels), generator=rng)
            losses, peaks = [], []
            for index in order.split(64):
                optimizer.zero_grad(set_to_none=True)
                logits = model(embedding, **{name: x[index] for name, x in fields.items()})
                loss = F.binary_cross_entropy_with_logits(logits, labels[index].float())
                loss.backward()
                losses.append(float(loss.detach()) * len(index))
                squared = sum(float(x.grad.double().square().sum()) for x in model.parameters())
                peaks.append(math.sqrt(squared))
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1, foreach=False)
                optimizer.step()
            trace.append((math.fsum(losses) / len(labels), max(peaks)))
    return model.export(), trace


class RuleReaderFitTests(unittest.TestCase):
    def test_registered_schedule_and_capacity(self):
        root = Path(__file__).resolve().parents[1]
        plan = json.loads((root / "experiments/encoder_v6/rule_reader_plan.json").read_text())
        cfg = plan["training"]
        self.assertEqual(tuple(cfg["seeds"]), SEEDS)
        self.assertEqual(tuple(cfg["arms"]), ARMS)
        self.assertEqual((worker.ARMS, worker.SEEDS), (ARMS, SEEDS))
        self.assertEqual((worker.BATCH, worker.EPOCHS, worker.CLIP), (64, 12, 1.0))
        self.assertEqual((worker.LR, worker.WEIGHT_DECAY), (0.001, 0.01))
        self.assertEqual(cfg["steps_per_fit"], cfg["rows"] // worker.BATCH * worker.EPOCHS)
        reader = RuleReader(seed=SEEDS[0])
        self.assertEqual(sum(p.numel() for p in reader.parameters()), plan["architecture"]["trainable_parameters"])
        self.assertEqual(plan["embedding"]["decoder_calls"], 0)

    def test_numpy_input_matched_dropout_batch_order_labels_raw_norms_and_tail(self):
        embedding, fields, target, shuffled = examples(66)
        table = {k: x.numpy().copy() for k, x in fields.items()}
        for x in table.values():
            x.flags.writeable = False
        before = embedding.clone()
        seed = SEEDS[1]
        rng = torch.random.get_rng_state()
        with patch.object(worker, "SEEDS", (seed,)), patch.object(worker, "EPOCHS", 2):
            states, report = worker.fit(embedding, table, target.numpy(), shuffled.numpy())
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        self.assertTrue(torch.equal(embedding, before))
        self.assertTrue(all(np.array_equal(table[k], fields[k].numpy()) for k in fields))
        self.assertEqual(tuple(states), ARMS)
        self.assertEqual(tuple(report), ARMS)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        for arm, y in zip(ARMS, (target, shuffled), strict=True):
            expected, trace = independent(embedding, fields, y, seed)
            self.assertEqual(len(states[arm]), 1)
            self.assertEqual(len(report[arm]), 1)
            record = report[arm][0]
            self.assertEqual((record["seed"], record["pooling"], record["steps"]), (seed, "reader", 4))
            self.assertIs(record["reload_exact"], True)
            self.assertEqual(record["max_grad_norm"], max(e["max_grad_norm"] for e in record["epochs"]))
            self.assertGreater(record["max_grad_norm"], 1)
            for i, (epoch, (loss, peak)) in enumerate(zip(record["epochs"], trace, strict=True), 1):
                self.assertEqual((epoch["epoch"], epoch["steps"]), (i, 2))
                self.assertAlmostEqual(epoch["mean_loss"], loss, places=6)
                self.assertTrue(math.isclose(epoch["max_grad_norm"], peak, rel_tol=1e-5))
            self.assertEqual(states[arm][0].keys(), expected.keys())
            for key, tensor in states[arm][0].items():
                self.assertEqual(tensor.device.type, "cpu")
                self.assertEqual(tensor.dtype, torch.float32)
                self.assertFalse(tensor.requires_grad)
                self.assertTrue(torch.equal(tensor, expected[key]), (arm, key))
        self.assertFalse(torch.equal(states["reader"][0]["query"], states["shuffled"][0]["query"]))

    def test_final_seeds_restored_without_dropout_and_replayed_in_original_order(self):
        embed, fields, target, shuffled = examples(8)
        with patch.object(worker, "EPOCHS", 1):
            states, report = worker.fit(embed, fields, target, shuffled)
        models = worker.restore(states, torch.device("cpu"))
        for arm in ARMS:
            self.assertEqual([row["seed"] for row in report[arm]], list(SEEDS))
            for model, state in zip(models[arm], states[arm], strict=True):
                self.assertFalse(model.training)
                self.assertTrue(all(not p.requires_grad for p in model.parameters()))
                for key, x in model.state_dict().items():
                    self.assertTrue(torch.equal(x, state[key]))
                    self.assertNotEqual(x.data_ptr(), state[key].data_ptr())
        sizes = []
        for readers in models.values():
            for reader in readers:
                reader.register_forward_hook(lambda m, args, output: sizes.append(len(output)))
        _, test, _, _ = examples(65)
        scores = worker.predict(models, embed, test)
        self.assertEqual(sorted(sizes), [1] * 6 + [64] * 6)
        replay = worker.predict(worker.restore(states, "cpu"), embed, {k: x.numpy() for k, x in test.items()})
        self.assertEqual(tuple(scores), ARMS)
        for arm, output in scores.items():
            self.assertEqual(output.shape, (3, 65))
            self.assertEqual(output.device.type, "cpu")
            self.assertEqual(output.dtype, torch.float32)
            self.assertFalse(output.requires_grad)
            self.assertTrue(torch.equal(output, replay[arm]))
            for i, state in enumerate(states[arm]):
                reference = RuleReader.restore(state).eval()(embed, **test)
                torch.testing.assert_close(output[i], reference, rtol=2e-5, atol=1e-5)

    def test_reject_label_leakage_changed_shapes_and_nonfinite_updates(self):
        embed, fields, target, shuffled = examples(8)
        for table, y, permutation in (
            (fields | {"target": target}, target, shuffled),
            (fields | {"reverse": target}, target, shuffled),
            (fields | {"cue": fields["cue"].float()}, target, shuffled),
            (fields | {"ids": np.ma.array(fields["ids"].numpy())}, target, shuffled),
            (fields | {"current": fields["prior"]}, target, shuffled),
            (fields, target[:, None], shuffled),
            (fields, target, shuffled[:-1]),
            (fields, target.long(), shuffled),
        ):
            with self.assertRaises(ValueError):
                worker.fit(embed, table, y, permutation)

        def corrupt(optimizer):
            with torch.no_grad():
                optimizer.param_groups[0]["params"][0].fill_(float("inf"))

        with patch.object(torch.optim.AdamW, "step", corrupt), self.assertRaises(FloatingPointError):
            worker.fit(embed, fields, target, shuffled)

    def test_reject_unknown_checkpoints_nonfrozen_models_and_extra_fields(self):
        states = initial_states()
        for invalid in (
            states | {"old": []}, states | {"shuffled": states["shuffled"][:2]},
            {"reader": states["reader"]},
        ):
            with self.assertRaises(ValueError):
                worker.restore(invalid, "cpu")
        models = worker.restore(states, "cpu")
        states["shuffled"][0]["query"].fill_(float("nan"))
        with self.assertRaises(ValueError):
            worker.restore(states, "cpu")
        embed, fields, target, _ = examples(8)
        with self.assertRaises(ValueError):
            worker.predict(models, embed, fields | {"permission": target})
        models["shuffled"][1].train()
        with self.assertRaises(ValueError):
            worker.predict(models, embed, fields)
        models["shuffled"][1].eval().requires_grad_(True)
        with self.assertRaises(ValueError):
            worker.predict(models, embed, fields)
