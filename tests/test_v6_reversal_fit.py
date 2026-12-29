import hashlib
import json
import math
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from inkling_duplex.reversal import Reversal
from scripts import v6_reversal_fit as fit


def tables():
    prompts = np.full((640, 256), -1, dtype=np.int64)
    replies = np.full((640, 2, 64), -1, dtype=np.int64)
    preference = np.arange(640) < 512
    prompts[:, :3] = [248045, 45, 248046]
    replies[:, 0, :3] = [10, 11, 248046]
    replies[preference, 1, :2] = [12, 248046]
    return prompts, replies, preference


class TinyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Module() for _ in range(24))
        for block in self.layers[-2:]:
            block.mlp = nn.Module()
            block.mlp.down_proj = nn.Linear(8, 8, bias=False)

    def forward(self, *, inputs_embeds, use_cache):
        if use_cache:
            raise AssertionError("Training must not reuse cached state")
        x = inputs_embeds
        for block in self.layers[-2:]:
            x = x + block.mlp.down_proj(x.cumsum(1) / 4)
        return SimpleNamespace(last_hidden_state=x)


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(90)
            self.model = TinyDecoder()
            self.embed = nn.Embedding(32, 8)
            self.head = nn.Linear(8, 32, bias=False)
            self.head.weight = self.embed.weight
            self.eval().requires_grad_(False)
            self.embed.weight.mul_(0.4)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head


def small():
    prompts = torch.tensor([[3, i + 4, 18] for i in range(12)])
    replies = torch.tensor([[[7, i + 4, 2, -1], [8, 20, 9, 2]] for i in range(12)])
    preference = torch.arange(12) < 8
    replies[~preference, 1] = -1
    return prompts, replies, preference


def dense(model, prompt, reply):
    gold = reply[reply >= 0]
    ids = torch.cat((prompt, gold[:-1]))[None]
    result = model.model(inputs_embeds=model.embed(ids), use_cache=False)
    logits = model.head(result.last_hidden_state[0, len(prompt) - 1 :])
    return logits.log_softmax(1)[torch.arange(len(gold)), gold]


def orders(n):
    rng = torch.Generator().manual_seed(296341)
    first = torch.randperm(n, generator=rng)
    second = torch.randperm(n, generator=rng)
    return {"first": first, "ce": second, "dpo": second}


def independent_training(lm, inputs):
    prompts, replies, preference = inputs
    states = {}
    for name, order in orders(len(prompts) // 4).items():
        if name == "first":
            student = Reversal(lm, seed=296341)
        else:
            student = Reversal.restore(lm, states["first"])
        if name == "dpo":
            teacher = Reversal.restore(lm, states["first"]).requires_grad_(False).bind(lm)
        policy = student.bind(lm)
        optimizer = torch.optim.AdamW(student.parameters(), lr=0.001, weight_decay=0.01)
        for index in order.tolist():
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for row in range(index * 4, index * 4 + 4):
                q, (win, lose) = prompts[row], replies[row]
                chosen = dense(policy, q, win)
                loss = -chosen.mean()
                if name == "dpo" and preference[row]:
                    gap = chosen.sum() - dense(policy, q, lose).sum()
                    anchor = dense(teacher, q, win).sum() - dense(teacher, q, lose).sum()
                    loss = loss - F.logsigmoid(0.1 * (gap - anchor))
                losses.append(loss)
            torch.stack(losses).mean().backward()
            nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        states[name] = student.export()
    return states


class ReversalFitTests(unittest.TestCase):
    def test_exact_cpu_tables_suffixes_and_group_membership(self):
        p, y, flags = tables()
        checked = fit.validate(p, y, flags)
        p[0, 0] = 7
        self.assertEqual(checked[0][0, 0], 248045)
        fit.validate(*checked)
        for bad in (
            (p.astype(np.int32), y, flags),
            (p, y[:, :1], flags),
            (p[:, :255], y, flags),
            (p, y, flags.astype(np.uint8)),
            (p, y, flags[:, None]),
            (p, y, ~flags),
            (p, y, np.roll(flags, 1)),
            (p, np.ma.array(y, mask=False), flags),
        ):
            with self.assertRaises(ValueError):
                fit.validate(*bad)
        for index, value in ((0, -1), (0, -2), (0, 248320), (5, 9)):
            changed = p.copy()
            changed[0, index] = value
            with self.assertRaises(ValueError):
                fit.validate(changed, y, flags)
        for row in (
            [], [248046], [7], [7, -1, 248046], [248044, 248046],
            [248046, 248046], [10, 11, 248046], [248320, 248046],
        ):
            changed = y.copy()
            changed[0, 1] = -1
            changed[0, 1, :len(row)] = row
            with self.assertRaises(ValueError):
                fit.validate(p, changed, flags)

    def test_production_entry_rejects_configuration_drift_and_toy_backbone(self):
        lm, arrays = TinyLM(), tables()
        for kwargs in (
            {"lr": 0.0}, {"lr": float("nan")}, {"clip": True}, {"clip": 2},
            {"seed": 296341.0}, {"seed": 296342}, {"weight_decay": -1},
        ):
            with self.assertRaisesRegex(ValueError, "settings"):
                fit.fit(lm, *arrays, **kwargs)
        with self.assertRaises(ValueError):
            fit.fit(lm, *arrays)

    def test_four_row_updates_match_dense_derivatives_and_fresh_adamw_forks(self):
        lm, inputs = TinyLM(), small()
        stamp = [(id(p), p._version) for p in lm.parameters()]
        rng = torch.random.get_rng_state()
        states, stats = fit._train(lm, inputs, stops=(2, 0))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        self.assertEqual(stamp, [(id(p), p._version) for p in lm.parameters()])
        self.assertTrue(all(p.grad is None for p in lm.parameters()))
        expected = independent_training(lm, inputs)
        self.assertEqual(states.keys(), expected.keys())
        self.assertEqual(stats.keys(), expected.keys())
        json.dumps(stats, allow_nan=False)
        for name, order in orders(3).items():
            for key, value in expected[name].items():
                torch.testing.assert_close(states[name][key], value, atol=2e-6, rtol=1e-4)
            report = stats[name]
            self.assertEqual((report["steps"], report["rows"], report["controls"]), (3, 12, 4))
            self.assertEqual(report["chosen_tokens"], 36)
            self.assertEqual(report["pairs"], 8 if name == "dpo" else 0)
            self.assertEqual(report["rejected_tokens"], 4 * report["pairs"])
            total = report["ce"] + report["dpo"] * report["pairs"] / 12
            self.assertAlmostEqual(report["loss"], total, places=6)
            self.assertGreater(report["mean_grad_norm"], 0)
            digest = hashlib.sha256(order.numpy().astype("<i8").tobytes()).hexdigest()
            self.assertEqual(report["order_sha256"], digest)
        self.assertGreater(stats["dpo"]["dpo"], 0)
        self.assertNotEqual(stats["ce"]["state_sha256"], stats["dpo"]["state_sha256"])
        common = stats["first"]["state_sha256"]
        self.assertEqual(stats["dpo"]["reference_sha256"], common)
        self.assertEqual(stats["ce"]["start_sha256"], common)
        self.assertEqual(stats["dpo"]["start_sha256"], common)
        self.assertIsNone(stats["first"]["reference_sha256"])
        self.assertIsNone(stats["ce"]["reference_sha256"])

    def test_reference_only_sees_eligible_pairs_and_controls_are_invariant(self):
        lm, inputs = TinyLM().half(), small()
        calls, references = [], []
        score = fit.score

        def observed(view, prompt, replies, **kw):
            ref = not torch.is_grad_enabled()
            calls.append((int(prompt[1]) - 4, len(replies), ref))
            if ref:
                references.append(weakref.ref(view))
                self.assertTrue(all(not p.requires_grad for p in view.parameters()))
            return score(view, prompt, replies, **kw)

        with patch.object(fit, "score", new=observed):
            expected, _ = fit._train(lm, inputs, stops=(2, 0))
        scheduled = []
        for name, order in orders(3).items():
            for index in order.tolist():
                for row in range(4 * index, 4 * index + 4):
                    paired = name == "dpo" and row < 8
                    if paired:
                        scheduled.append((row, 2, True))
                    scheduled.append((row, 2 if paired else 1, False))
        self.assertEqual(calls, scheduled)
        self.assertTrue(references and all(ref() is None for ref in references))
        inputs[1][8:, 1] = torch.tensor([11, 12, 13, 2])
        changed, _ = fit._train(lm, inputs, stops=(2, 0))
        for stage, state in expected.items():
            for key, value in state.items():
                self.assertEqual(value.dtype, torch.float32)
                self.assertTrue(torch.equal(value, changed[stage][key]))

    def test_nonfinite_or_zero_gradients_cannot_advance_the_optimizer(self):
        for value in (0.0, math.inf):
            lm = TinyLM()
            lm.embed.weight.fill_(value)
            with patch.object(torch.optim.AdamW, "step") as step:
                with self.assertRaises((ValueError, FloatingPointError)):
                    fit._train(lm, small(), stops=(2, 0))
                step.assert_not_called()

    def test_unscale_precedes_global_clipping_and_extreme_gradients_fail(self):
        p = nn.Parameter(torch.zeros(2))
        optimizer = torch.optim.SGD([p], lr=1.0)
        p.grad = torch.tensor([3.0, 4.0]) * 128
        self.assertEqual(fit._step(optimizer, (p,)), 5.0)
        torch.testing.assert_close(p.detach(), torch.tensor([-0.6, -0.8]))
        before = p.detach().clone()
        for value in (1e-45, float("inf"), float("nan")):
            p.grad = torch.full_like(p, value)
            with self.assertRaises((FloatingPointError, RuntimeError)):
                fit._step(optimizer, (p,))
            self.assertTrue(torch.equal(p.detach(), before))

    def test_strict_frozen_reload_does_not_alias_or_accept_a_swapped_branch(self):
        lm = TinyLM()
        states, stats = fit._train(lm, small(), stops=(2, 0))
        layers = fit.reload(lm, states, stats)
        for name, layer in layers.items():
            self.assertFalse(layer.training)
            for k, p in layer.named_parameters():
                self.assertFalse(p.requires_grad)
                self.assertNotEqual(p.data_ptr(), states[name][k].data_ptr())
                self.assertTrue(torch.equal(p, states[name][k]))
        for invalid in ({}, states | {"extra": {}}, states | {"dpo": states["ce"]}):
            with self.assertRaises(ValueError):
                fit.reload(lm, invalid, stats)
        key = next(iter(states["first"]))
        states["first"][key].fill_(float("nan"))
        with self.assertRaises(ValueError):
            fit.reload(lm, states)
