import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from scripts import v6_scope_fit as scope


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Identity() for _ in range(24))

    def forward(self, *, inputs_embeds, use_cache):
        if use_cache:
            raise AssertionError("Unexpected KV cache")
        for layer in self.layers:
            inputs_embeds = layer(inputs_embeds)
        return SimpleNamespace(last_hidden_state=inputs_embeds)


class FrozenLM(nn.Module):
    def __init__(self, vocab=248320):
        super().__init__()
        weights = torch.arange(vocab, dtype=torch.int64).remainder(13).half().div_(128)
        self.embed = nn.Embedding.from_pretrained(weights[:, None].expand(-1, 1024))
        self.model = Body()
        self.flag = nn.Parameter(torch.zeros(()), requires_grad=False)
        self.eval()

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.embed


def table(start, counts):
    n = sum(counts)
    ids = np.full((n, 192), -1, dtype=np.int64)
    ids[:, :6] = np.arange(6)
    ids[:, 0] = start + np.arange(n)
    ids[::2, 6] = 1
    prior = np.zeros_like(ids, dtype=bool)
    current = prior.copy()
    prior[:, 1:3], current[:, 4:6] = True, True
    return {"ids": ids, "prior": prior, "current": current, "cue": np.repeat(np.arange(3, dtype=np.int64), counts)}


def states(names, offset):
    return {
        name: [{"value": torch.tensor(offset + 10 * j + i, dtype=torch.float32)} for i in range(3)]
        for j, name in enumerate(names)
    }


class Readout(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.value = nn.Parameter(state["value"].clone(), requires_grad=False)
        self.eval()


def restore(state, device):
    return {name: [Readout(row).to(device) for row in seed] for name, seed in state.items()}


def predict(models, numbers):
    return {k: torch.stack([model.value + numbers.float() for model in group]) for k, group in models.items()}


class TestReaderIntegration(unittest.TestCase):
    def test_real_extract_and_both_readouts_on_tiny_frozen_numeric_inputs(self):
        lm = FrozenLM(16)
        rows = {k: v[:, :7] if v.ndim == 2 else v for k, v in table(1, (1, 1, 1)).items()}

        def constant(reader, value):
            reader.eval().requires_grad_(False)
            for p in reader.parameters():
                p.zero_()
            reader.bias[:2].fill_(value)
            return [reader] * 3

        large = {
            k: constant(scope.grounded.Grounded(seed=1, pooling="mean" if k == "mean" else "attention"), i)
            for i, k in enumerate(scope.grounded.ARMS, 1)
        }
        small = {k: constant(scope.cheap.RuleReader(seed=2), i) for i, k in enumerate(scope.cheap.ARMS, 4)}
        pair = large, small
        with patch.object(scope, "TOKENS", (1, 2)):
            scores, signature = scope._predict(lm, lm.embed.weight, rows, pair, pair)
        self.assertEqual(set(scores), set(scope.ARMS))
        self.assertEqual(len(signature), 64)
        for i, arm in enumerate(("attention", "mean", "shuffled", "reader", "reader_shuffled"), 1):
            np.testing.assert_array_equal(scores[arm], np.full((3, 3), i, dtype=np.float32))
            prefix = "p43_" if i < 4 else "p44_"
            np.testing.assert_array_equal(scores[prefix + arm], scores[arm])
        np.testing.assert_array_equal(scores["base"], [[1 / 16, 5 / 16, 1 / 16]])
        self.assertFalse(lm.model.layers[19]._forward_hooks)


class TestScopeKernel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        target = np.arange(4096) % 2 == 0
        control = target.copy()
        control[:1536] = ~control[:1536]
        cls.train = table(0, (2048, 2048, 0)) | {"target": target, "shuffled": control}
        cls.panels = {
            "p45": table(8000, (42, 42, 42)), "p43": table(6000, (224, 224, 64)),
            "p48": table(5000, (320, 320, 320)), "p44": table(6600, (384, 384, 384)),
        }

    def setUp(self):
        self.lm = FrozenLM()
        self.p43 = states(("attention", "mean", "shuffled"), 300)
        self.p44 = states(("reader", "shuffled"), 400)
        self.learned = states(("attention", "mean", "shuffled"), 100)
        self.small = states(("reader", "shuffled"), 200)
        self.fault = None
        self.stages = []
        self.calls = []
        self.captured = self.enterContext(patch.object(scope.extract, "collect", side_effect=self.collect))
        self.large_fit = self.enterContext(patch.object(scope.grounded, "fit", side_effect=self.fit))
        self.cheap_fit = self.enterContext(patch.object(scope.cheap, "fit", side_effect=self.fit_cheap))
        self.large_load = self.enterContext(patch.object(scope.grounded, "restore", side_effect=restore))
        self.cheap_load = self.enterContext(patch.object(scope.cheap, "restore", side_effect=restore))
        self.enterContext(patch.object(scope.grounded, "predict", side_effect=self.grounded))
        self.enterContext(patch.object(scope.cheap, "predict", side_effect=self.cheap))

    def collect(self, lm, rows, tokens):
        self.assertIs(lm, self.lm)
        self.assertEqual(tokens, (10533, 27083))
        self.assertEqual(set(rows), {"ids", "current", "prior", "cue"})
        self.calls.append(len(rows["cue"]))
        offsets = rows["ids"][:, 0].astype(np.float32)
        hidden = torch.from_numpy(offsets.copy())
        base = offsets[None, :]
        if len(self.calls) == 3:
            if self.fault == "tap":
                hidden[-1] *= -1
            if self.fault == "base":
                base[0, -1] += 1
        return {"hidden": hidden, "cue": torch.from_numpy(rows["cue"])}, base

    def fit(self, features, target, control):
        self.assertEqual(self.calls, [4096])
        torch.testing.assert_close(features["hidden"], torch.arange(4096, dtype=torch.float32))
        for y, field in ((target, "target"), (control, "shuffled")):
            self.assertEqual(y.dtype, torch.bool)
            np.testing.assert_array_equal(y.cpu().numpy(), self.train[field])
        if self.fault == "lm":
            self.lm.flag.add_(1)
        return self.learned, {"large": 1}

    def fit_cheap(self, embedding, rows, target, control):
        self.assertEqual(self.calls, [4096])
        self.assertEqual(embedding.data_ptr(), self.lm.embed.weight.data_ptr())
        self.assertFalse(embedding.requires_grad)
        self.assertEqual(set(rows), {"ids", "current", "prior", "cue"})
        self.assertIs(rows["ids"], self.train["ids"])
        np.testing.assert_array_equal(target, self.train["target"])
        np.testing.assert_array_equal(control, self.train["shuffled"])
        return self.small, {"small": 1}

    def grounded(self, models, features):
        out = predict(models, features["hidden"])
        if self.fault == "reader":
            models["mean"][0].value.add_(1)
        if self.fault == "nan":
            out["attention"][1, -1] = float("nan")
        if self.fault == "shape":
            out["mean"] = out["mean"][:-1]
        return out

    def cheap(self, models, embedding, rows):
        self.assertEqual(set(rows), {"ids", "current", "prior", "cue"})
        self.assertEqual(embedding.data_ptr(), self.lm.embed.weight.data_ptr())
        out = predict(models, torch.from_numpy(rows["ids"][:, 0]))
        if models["reader"][0].value == 400 and self.fault == "signed_zero":
            out["shuffled"][2, -1] = -0.0 if len(self.calls) == 3 else 0.0
        return out

    def invoke(self):
        return scope.run(
            self.lm, self.train, self.panels, self.p43, self.p44,
            progress=lambda stage, seconds: self.stages.append((stage, seconds)),
        )

    def test_fit_once_and_exact_replay_for_every_arm_and_panel(self):
        saved, scores, stats = self.invoke()
        self.assertIs(saved["grounded"], self.learned)
        self.assertIs(saved["cheap"], self.small)
        self.assertEqual(set(saved), {"grounded", "cheap"})
        self.large_fit.assert_called_once()
        self.cheap_fit.assert_called_once()
        self.assertEqual(self.calls, [4096, 960, 960, 512, 512, 1152, 1152, 126, 126])
        self.assertEqual(self.large_load.call_count, 10)
        self.assertEqual(self.cheap_load.call_count, 10)
        self.assertEqual(stats["seeds"], [296311, 296312, 296313])
        self.assertEqual(stats["action_tokens"], [10533, 27083])
        self.assertEqual(stats["grounded"], {"large": 1})
        self.assertEqual(stats["cheap"], {"small": 1})
        self.assertTrue(stats["unchanged"] and stats["replay"])
        self.assertEqual(stats, json.loads(json.dumps(stats, allow_nan=False)))
        self.assertEqual(list(stats["timing"].items()), self.stages)
        self.assertEqual(list(stats["timing"]), [
            "train", "grounded", "cheap", "p48", "p48_replay", "p43", "p43_replay",
            "p44", "p44_replay", "p45", "p45_replay",
        ])
        self.assertTrue(all(seconds >= 0 for _, seconds in self.stages))
        self.assertEqual(stats["tables"]["train"]["backbone_calls"], 257)
        self.assertEqual(stats["tables"]["p45"]["backbone_calls"], 18)
        self.assertEqual(stats["tables"]["p45"]["backbone_tokens"], 2 * (63 * 13 + 96))
        self.assertEqual(set(scores), {"p43", "p44", "p45", "p48"})
        expected = {
            "attention": 100, "mean": 110, "shuffled": 120, "reader": 200, "reader_shuffled": 210,
            "p43_attention": 300, "p43_mean": 310, "p43_shuffled": 320,
            "p44_reader": 400, "p44_reader_shuffled": 410, "base": 0,
        }
        for name, result in scores.items():
            self.assertEqual(set(result), set(expected))
            self.assertEqual(len(stats["tables"][name]["features_sha256"]), 64)
            for arm, offset in expected.items():
                seeds = 1 if arm == "base" else 3
                ids = self.panels[name]["ids"][:, 0]
                self.assertEqual(result[arm].dtype, np.float32)
                np.testing.assert_array_equal(result[arm], ids[None, :] + offset + np.arange(seeds)[:, None])

    def test_reject_unblinded_incomplete_aliased_or_malformed_panels_before_fit(self):
        good = self.panels["p45"]
        repeated = good["ids"].copy()
        repeated[-1] = repeated[0]
        duplicate = good["ids"].copy()
        duplicate[0] = self.train["ids"][0]
        altered = good["prior"].copy()
        altered[0, 5] = True
        for bad in (
            good | {"label": good["cue"]},
            good | {"ids": repeated}, good | {"ids": duplicate}, good | {"prior": altered},
            good | {"cue": np.zeros(126, np.int64)}, good | {"cue": good["cue"].astype(np.int32)},
            {k: v[:-1] for k, v in good.items()},
            {k: v[:, :-1] if v.ndim == 2 else v for k, v in good.items()},
        ):
            with self.assertRaises(ValueError):
                scope.run(self.lm, self.train, self.panels | {"p45": bad}, self.p43, self.p44)
        for name in self.panels:
            with self.assertRaises(ValueError):
                scope.run(self.lm, self.train, {k: v for k, v in self.panels.items() if k != name}, self.p43, self.p44)
        self.captured.assert_not_called()
        self.large_fit.assert_not_called()
        self.cheap_fit.assert_not_called()

    def test_reject_wrong_training_control_schedule_and_backbone(self):
        for bad in (self.train | {"shuffled": ~self.train["target"]}, self.train | {"target": self.train["cue"]}):
            with self.assertRaises(ValueError):
                scope.run(self.lm, bad, self.panels, self.p43, self.p44)
        for module, key in ((scope.cheap, "LR"), (scope.grounded, "EPOCHS"), (scope.extract, "TAP")):
            with patch.object(module, key, 0), self.assertRaises(ValueError):
                self.invoke()
        for lm in (FrozenLM(32), FrozenLM().train(), FrozenLM().requires_grad_(True)):
            with self.assertRaises(ValueError):
                scope.run(lm, self.train, self.panels, self.p43, self.p44)
        self.captured.assert_not_called()

    def test_detect_frozen_weight_mutation_invalid_shape_or_nonfinite_scores(self):
        for fault in ("lm", "reader", "nan", "shape"):
            self.fault = fault
            self.calls.clear()
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.invoke()

    def test_bitwise_replay_covers_features_base_and_prior_cheap_shuffled(self):
        for fault in ("tap", "base", "signed_zero"):
            self.fault = fault
            self.calls.clear()
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "exact replay"):
                self.invoke()
            self.assertEqual(self.calls, [4096, 960, 960])
