import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from inkling_duplex.acoustic_generation import greedy_tokens, sequence_log_probabilities
from inkling_duplex.thinking_reft import MARKERS, PromptEdit, text_ids, train_anchor
from scripts import v6_thinking_reft_gpu as worker
from scripts.v6_thinking_reft_score import gate, score


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity()])
        self.calls = []

    def forward(self, inputs_embeds, use_cache, cache=None):
        before = inputs_embeds.cumsum(1)
        if cache is not None:
            before = before + cache
        after = self.layers[0](before)
        self.calls.append((before.detach(), after.detach()))
        return SimpleNamespace(last_hidden_state=after.cumsum(1), cache=after[:, -1:])


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Body()
        self.embed = nn.Embedding(32, 8)
        self.head = nn.Linear(8, 32)
        self.eval().requires_grad_(False)
        self.embed.weight.copy_(torch.arange(256).reshape(32, 8) / 256)
        self.head.weight.copy_(torch.arange(256).reshape(32, 8).sin() / 16)
        self.head.bias.zero_()
        self.head.bias[5] = 50

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head


def intervention(arm="context"):
    edit = PromptEdit(arm, 0, 0, torch.ones(8), 2, 17)
    with torch.no_grad():
        edit.read.copy_(torch.eye(2, 8))
        edit.write.copy_(torch.eye(8, 2))
        edit.codes.copy_(torch.arange(1, 11).reshape(5, 2) / 10)
    return edit


class InterventionTest(unittest.TestCase):
    def setUp(self):
        self.model = Toy()
        self.prompts = torch.tensor([[3, 4, 5, 0], [3, 4, 5, 7]])
        self.answers = torch.tensor([[9, 10, 1], [11, 1, 0]])
        self.codes = torch.tensor([0, 4])
        self.cfg = {"pad": 0, "stops": [1, 0], "vocab_chunk": 3, "max_new_tokens": 3,
                    "beta": 4, "nll_weight": 0.25}

    def test_exact_marker_removal(self):
        start, slot, end = MARKERS
        ids = torch.tensor([[3, start, *([slot] * 8), end, 4, 0],
                            [6, 7, start, *([slot] * 8), end, 8]])
        self.assertEqual(text_ids(ids, 0).tolist(), [[3, 4, 0], [6, 7, 8]])
        for i, value in ((0, slot), (3, 4), (1, end), (0, 0)):
            broken = ids.clone()
            broken[0, i] = value
            with self.assertRaises(ValueError):
                text_ids(broken, 0)

    def test_exact_budget_and_zero_initial_delta(self):
        for arm in worker.ARMS:
            edit = PromptEdit(arm, 16, 0, torch.ones(1024), 2, 291410)
            self.assertEqual(sum(p.numel() for p in edit.parameters()), 4106)
            self.assertFalse(edit.anchor.requires_grad)
            self.assertEqual(edit(torch.ones(2, 1024), self.codes).count_nonzero(), 0)

    def test_teacher_edits_only_last_nonpad_per_row(self):
        edit = intervention()
        with edit.attached(self.model) as trace:
            sequence_log_probabilities(self.model, self.prompts, self.answers, 0, edit, self.codes)
        before, after = self.model.model.calls[0]
        self.assertEqual((before != after).any(-1).nonzero().tolist(), [[0, 2], [1, 3]])
        self.assertEqual((trace["teacher"], trace["teacher_positions"], trace["greedy"]), (2, 5, 0))

    def test_keyword_layer_preserves_dtype_and_other_arguments(self):
        class Block(nn.Module):
            def forward(self, *, hidden_states, marker):
                return hidden_states, marker

        block = Block()
        self.model.model.layers[0] = block
        edit = intervention()
        x = self.model.embed(self.prompts).half()
        with edit.attached(self.model):
            edit.inject(self.prompts, x, self.codes)
            updated, marker = block(hidden_states=x, marker=17)
        self.assertEqual((updated.dtype, marker), (torch.float16, 17))
        self.assertEqual((x != updated).any(-1).nonzero().tolist(), [[0, 2], [1, 3]])

    def test_greedy_prefill_once_and_cache_untouched(self):
        edit = intervention()
        with edit.attached(self.model) as trace:
            greedy_tokens(self.model, self.prompts[:, :3], 0, [1, 0], 3, edit, self.codes)
        prefill, *cached = self.model.model.calls
        self.assertEqual((prefill[0] != prefill[1]).any(-1).nonzero().tolist(), [[0, 2], [1, 2]])
        self.assertEqual((trace["greedy_positions"], trace["cached"]), (4, 4))
        self.assertTrue(all(torch.equal(a, b) for a, b in cached))

    def test_malformed_or_double_requests_fail_and_detach(self):
        edit = intervention()
        ids = self.prompts
        x = self.model.embed(ids)
        with edit.attached(self.model):
            for codes in (self.codes[:1], torch.tensor([-1, 0]), torch.tensor([0, 5])):
                with self.assertRaises(ValueError):
                    edit.inject(ids, x, codes)
        with self.assertRaises(RuntimeError), edit.attached(self.model):
            edit.inject(ids, x, self.codes)
            edit.inject(ids, x, self.codes)
        with self.assertRaises(RuntimeError), edit.attached(self.model):
            edit.inject(ids, x, self.codes)
        with self.assertRaises(ValueError), edit.attached(self.model):
            edit.inject(ids, x, self.codes)
            self.model.model.layers[0](x[:, :2])
        self.assertIs(self.model.model.layers[0](x), x)

    def test_anchor_uses_each_prompt_end(self):
        anchor = train_anchor(self.model, 0, self.prompts, 0)
        states = self.model.embed(self.prompts).cumsum(1)
        self.assertTrue(torch.equal(anchor, (states[0, 2] + states[1, 3]) / 2))

    def test_loss_and_exchange_alignment(self):
        edit = intervention()
        data = {"audio": self.prompts[:1].expand(2, -1), "target": self.answers,
                "codes": self.codes, "pairs": torch.tensor([[0, 1]])}
        inputs = worker.native.examples(data, torch.tensor([0]), torch.tensor([False]))
        crossed = worker.native.examples(data, torch.tensor([0]), torch.tensor([True]))
        self.assertEqual(inputs[2].tolist(), [0, 0, 4, 4])
        self.assertEqual(crossed[2].tolist(), [4, 4, 0, 0])
        self.assertTrue(torch.equal(inputs[1], crossed[1]))
        frozen = worker.native.parameter_versions(self.model)
        with edit.attached(self.model):
            values = worker.native.training_scores(self.model, edit, self.cfg, inputs, "direct")
            worker.native.objective(values, self.cfg, "direct").mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in edit.parameters()))
        self.assertEqual(worker.native.parameter_versions(self.model), frozen)

    def test_one_pair_adam_and_checkpoint_round_trip(self):
        cfg = self.cfg | {"lr": 0.025, "weight_decay": 0.01, "clip_grad": 1, "epochs": 1,
                          "micro_pairs": 1, "batch_pairs": 1, "rank": 2, "layer": 0,
                          "seed": 291410, "parameters": 42}
        data = {"audio": self.prompts[:1].expand(2, -1), "target": self.answers,
                "codes": self.codes, "pairs": torch.tensor([[0, 1]])}
        edit = worker.new_edit(self.model, cfg, "exchange", torch.ones(8))
        initial = worker.native.audit.model_hash(edit)
        with tempfile.TemporaryDirectory() as folder:
            restored, report = worker.fit(self.model, edit, data, cfg, Path(folder) / "toy.pt")
        self.assertEqual(report["positions"]["teacher_positions"], 8)
        self.assertEqual(report["swaps"], [int(worker.native.base.exchange(1, 1, cfg["seed"]).sum())])
        self.assertEqual(report["trained"], worker.native.audit.model_hash(restored))
        self.assertNotEqual(report["trained"], initial)

    def test_grid_controls_and_disabled_parity(self):
        panels = [{"audio": ids.expand(5, -1), "codes": torch.arange(5),
                   "candidates": self.answers.expand(5, -1, -1)} for ids in self.prompts]
        raw = worker.baseline.evaluate(self.model, worker.Unmodified(), panels, self.cfg, False)
        zero, counts, effect = worker.evaluate(self.model, intervention(), panels, self.cfg, True)
        self.assertEqual(worker.verify_zero(raw, zero)["max_logp_error"], 0)
        self.assertEqual(counts["bypass"], 30)
        self.assertIsNone(effect)
        for arm in ("context", "pooled", "shift"):
            _, trace, effect = worker.evaluate(self.model, intervention(arm), panels, self.cfg)
            self.assertEqual((trace["greedy"], trace["teacher"], trace["cached"]), (10, 20, 20))
            self.assertEqual(effect > 1e-6, arm == "context")
        zero["generated"][0, 0, 0] += 1
        with self.assertRaises(ValueError):
            worker.verify_zero(raw, zero)


class ContractTest(unittest.TestCase):
    def test_anonymous_alignment_and_all_codes(self):
        start, slot, end = MARKERS
        prompt = torch.tensor([7, start, *([slot] * 8), end, 8, 0])

        def load(codes):
            n = len(codes)
            batch = {"audio": prompt.expand(n, -1), "codes": codes,
                     "pairs": torch.combinations(torch.arange(n)), "target": torch.arange(n)[:, None]}
            cfg = {"pad": 0, "examples": {"train": [n, len(batch["pairs"])]}}
            with patch.object(worker.native, "load", return_value=batch):
                return worker.language(None, {"files": {"train": {}}}, "train", cfg)

        data = load(torch.arange(5))
        self.assertEqual(data["audio"].tolist(), [[7, 8, 0]] * 5)
        self.assertTrue(torch.equal(data["codes"], data["target"][:, 0]))
        audit = worker.alignment(data)
        self.assertEqual((audit["codes"], audit["pairs"]), ([1] * 5, 10))
        data["target"] = data["target"].flip(0)
        self.assertNotEqual(worker.alignment(data)["text_and_targets"], audit["text_and_targets"])
        for codes in (torch.arange(4), torch.arange(5).flip(0)):
            with self.assertRaises(ValueError):
                load(codes)

    def test_split_filter_precedes_file_access(self):
        with patch.object(worker.native, "load") as read:
            with self.assertRaises(ValueError):
                worker.language(None, {}, "test", {})
            read.assert_not_called()
        with patch.object(worker.qa, "digest") as digest:
            with self.assertRaises(ValueError):
                worker.configuration(Path.cwd(), {"files": {"test_code.npz": ""}, "study": worker.STUDY}, worker.STUDY)
            digest.assert_not_called()

    def test_pinned_scope_and_code_order(self):
        path = Path(__file__).resolve().parents[1] / "experiments/encoder_v6/thinking_reft_plan.json"
        plan = json.loads(path.read_bytes())
        shapes = dict.fromkeys(("audio", "codes", "target", "pairs"), [])
        files = {k: {"file": k + "_code.npz", "sha": "a" * 64, "shapes": shapes} for k in worker.PARTS}
        manifest = {"files": files, "design": "b" * 64, "stops": [1, 248044]}
        self.assertEqual(worker.settings(plan, manifest)["parameters"], 4106)
        for change in ({"split": ["train", "val", "test"]}, {"labels": plan["labels"][::-1]}):
            with self.assertRaises(ValueError):
                worker.settings(plan | change, manifest)
        files["train"]["file"] = "val_code.npz"
        with self.assertRaises(ValueError):
            worker.settings(plan, manifest)

    def test_score_requires_full_validation_and_both_script_gains(self):
        with self.assertRaises(ValueError):
            score({"clips": [{"split": "test"}] * 50}, {}, dict.fromkeys(worker.OUTPUTS), {})
        control = {"scripts": {k: {"both": 1, "free": 1} for k in ("0", "1")}}
        results = {name: {"routes": {"gated": deepcopy(control)}} for name in worker.OUTPUTS}
        results["context"]["grid"] = {"empty": 0, "truncated": 0}
        routes = results["context"]["routes"]
        routes.update(permuted_gated=deepcopy(control), swapped_gated=deepcopy(control))
        for counts in routes["gated"]["scripts"].values():
            counts.update(both=3, free=2)
        effects = dict.fromkeys(worker.OUTPUTS, 0.0)
        effects.update(context=0.02, zero=None)
        self.assertTrue(gate(results, effects)["passed"])
        routes["gated"]["scripts"]["0"]["free"] = 1
        self.assertFalse(gate(results, effects)["passed"])
