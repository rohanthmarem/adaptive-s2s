import unittest
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from inkling_duplex.tone_attention import ToneAttention
from scripts.v6_tone_attention_fit import AttentionTrainer


SETTINGS = dict(seed=23, lr=0.001, weight_decay=0.1, clip=0.01, pad=15, stops=[16, 15], chunk=3)


class SmallHead(nn.Linear):
    def forward(self, x):
        self.shapes.append(tuple(x.shape))
        return super().forward(x)


class SmallDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Module() for _ in range(24))
        for i in (19, 23):
            layer = self.layers[i]
            layer.block_type = "full_attention"
            layer.self_attn = nn.Module()
            layer.self_attn.v_proj = nn.Linear(8, 8, bias=False)
            layer.self_attn.o_proj = nn.Linear(8, 8, bias=False)

    def forward(self, *, inputs_embeds, use_cache):
        if use_cache:
            raise AssertionError("Unexpected training cache")
        x = inputs_embeds
        for i in (19, 23):
            attn = self.layers[i].self_attn
            x = x + attn.o_proj(attn.v_proj(x).cumsum(dim=1).tanh())
        return SimpleNamespace(last_hidden_state=x)


class SmallLM(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(61)
            self.embed = nn.Embedding(17, 8)
            self.model = SmallDecoder()
            self.head = SmallHead(8, 17, bias=False)
        self.half()
        self.head.weight = self.embed.weight
        self.head.shapes = []
        self.eval().requires_grad_(False)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head


def tables():
    answers = torch.tensor(
        [[5, 6, 16, -1, -1], [7, 16, -1, -1, -1], [8, 9, 10, 11, 16], [2, 10, 3, 16, -1]]
    )
    return {
        "prompts": torch.tensor([[1, 2, 3, -1], [4, -1, -1, -1]]),
        "targets": torch.stack((answers, torch.tensor([[i, 16, -1, -1, -1] for i in range(4)]))),
        "shuffled": torch.tensor([[2, 0, 3, 1], [1, 3, 0, 2]]),
    }


def dense_reference(lm, adapter):
    x = torch.tensor(
        [
            [1, 2, 3, 5, 6, 15, 15],
            [1, 2, 3, 7, 15, 15, 15],
            [1, 2, 3, 8, 9, 10, 11],
            [1, 2, 3, 2, 10, 3, 15],
        ]
    )
    y = torch.tensor(
        [
            [-100, -100, 5, 6, 16, -100, -100],
            [-100, -100, 7, 16, -100, -100, -100],
            [-100, -100, 8, 9, 10, 11, 16],
            [-100, -100, 2, 10, 3, 16, -100],
        ]
    )
    view = adapter.bind(lm, torch.tensor([2, 0, 3, 1]))
    hidden = view.model(inputs_embeds=lm.embed(x), use_cache=False).last_hidden_state
    logits = lm.head(hidden).float()
    terms = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(y)
    nll = (terms.sum(1) / torch.tensor([3, 2, 5, 4])).mean()
    stop = terms[y == 16].mean()
    ordinary = terms[(y >= 0) & (y != 16)].mean()
    loss = nll + 0.10 * stop
    loss.backward()
    norm = nn.utils.clip_grad_norm_(adapter.parameters(), SETTINGS["clip"])
    return x, dict(
        loss=loss.item(),
        nll=nll.item(),
        stop_nll=stop.item(),
        ordinary_nll=ordinary.item(),
        token_nll=terms[y >= 0].mean().item(),
        grad_norm=norm.item(),
    )


class AttentionFitTests(unittest.TestCase):
    def test_streamed_nll_and_all_gradients_match_dense_reference(self):
        lm = SmallLM()
        trainer = AttentionTrainer(lm, arm="shuffled", **SETTINGS)
        with torch.no_grad():
            for branch in trainer.adapter.projections.values():
                branch.B.copy_(torch.arange(branch.B.numel()).view_as(branch.B).sin() / 8)
        reference = ToneAttention(lm)
        reference.load_state_dict(trainer.state())
        x, expected = dense_reference(lm, reference)
        lm.head.shapes.clear()
        seen = []
        with lm.embed.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0])):
            stats = trainer.step(tables(), torch.tensor(0))
        self.assertEqual(len(seen), 1)
        self.assertTrue(torch.equal(seen[0], x))
        self.assertEqual(lm.head.shapes, [(3, 8)] * 4 + [(2, 8)])
        self.assertGreater(expected["grad_norm"], SETTINGS["clip"])
        for key, value in expected.items():
            self.assertAlmostEqual(stats[key], value, delta=2e-5)
        for p, q in zip(trainer.adapter.parameters(), reference.parameters(), strict=True):
            self.assertEqual(p.dtype, torch.float32)
            self.assertTrue(q.grad.count_nonzero())
            torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-3)
        self.assertTrue(all(p.grad is None for p in lm.parameters()))

    def test_matched_initialization_order_controls_and_shared_gain_freeze(self):
        lm, batch = SmallLM(), tables()
        arms = {
            k: AttentionTrainer(lm, arm=k, **SETTINGS) for k in ("context", "shuffled", "shared")
        }
        initial = arms["context"].state()
        for trainer in arms.values():
            for key, tensor in trainer.state().items():
                self.assertTrue(torch.equal(initial[key], tensor))
        losses = [t.step(batch, 0)["loss"] for t in arms.values()]
        self.assertEqual(len(set(losses)), 1)
        normal = arms["context"].adapter.projections["19_v_proj"].B.grad
        shuffled = arms["shuffled"].adapter.projections["19_v_proj"].B.grad
        self.assertFalse(torch.equal(normal, shuffled))
        for trainer in arms.values():
            trainer.step(batch, 0)
            self.assertEqual(trainer.report()["steps"], 2)
            self.assertEqual(trainer.report()["queries"], 1)
        self.assertEqual(arms["shared"].report()["movement"]["G"], 0)
        self.assertGreater(arms["context"].report()["movement"]["G"], 0)
        batch["shuffled"][0] = torch.arange(4)
        with self.assertRaises(ValueError):
            arms["shuffled"].step(batch, 0)

    def test_weighted_report_and_exact_independent_reload(self):
        lm, batch = SmallLM(), tables()
        trainer = AttentionTrainer(lm, arm="context", **SETTINGS)
        results = [trainer.step(batch, i) for i in (0, 1)]
        report = trainer.report()
        counts = [report[k] for k in ("rows", "tokens", "ordinary", "stops")]
        self.assertEqual(counts, [8, 22, 14, 8])
        self.assertEqual(report["queries"], 2)
        self.assertEqual(report["peak_grad"], max(r["grad_norm"] for r in results))
        self.assertAlmostEqual(report["nll"], sum(r["nll"] for r in results) / 2)
        self.assertAlmostEqual(report["loss"], report["nll"] + 0.1 * report["stop_nll"])
        self.assertAlmostEqual(
            report["ordinary_nll"], sum(r["ordinary_nll"] * r["ordinary"] for r in results) / 14
        )
        self.assertAlmostEqual(
            report["token_nll"], (14 * report["ordinary_nll"] + 8 * report["stop_nll"]) / 22,
            delta=2e-6,
        )
        self.assertGreater(report["movement"]["total"], 0)
        state = trainer.state()
        loaded = trainer.reload(state)
        for p, q in zip(trainer.adapter.parameters(), loaded.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))
            self.assertFalse(q.requires_grad)
            self.assertNotEqual(p.data_ptr(), q.data_ptr())
        state["projections.19_v_proj.B"].add_(1)
        with self.assertRaises(ValueError):
            trainer.reload(state)

    def test_reject_incomplete_or_truncated_training_rows_before_scoring(self):
        lm = SmallLM()
        trainer = AttentionTrainer(lm, arm="context", **SETTINGS)
        for key, index, value in (
            ("prompts", (0, 0), -1),
            ("targets", (0, 0, 2), 4),
            ("targets", (0, 0, 0), 16),
            ("targets", (0, 0, 1), 15),
            ("targets", (0, 0, 0), 17),
            ("shuffled", (0, 0), 0),
        ):
            batch = tables()
            batch[key][index] = value
            with self.assertRaises(ValueError):
                trainer.step(batch, 0)
        batch = tables()
        del batch["shuffled"]
        with self.assertRaises(ValueError):
            trainer.step(batch, 0)
        for chunk in (0, 65):
            with self.assertRaises(ValueError):
                AttentionTrainer(lm, arm="context", **(SETTINGS | {"chunk": chunk}))
        self.assertEqual(lm.head.shapes, [])

    def test_nonfinite_vocab_loss_prevents_an_update(self):
        lm = SmallLM()
        trainer = AttentionTrainer(lm, arm="context", **SETTINGS)
        before = trainer.state()
        with torch.no_grad():
            lm.head.weight[0].fill_(torch.nan)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            trainer.step(tables(), 0)
        self.assertFalse(trainer.optimizer.state)
        for key, p in trainer.state().items():
            self.assertTrue(torch.equal(before[key], p))
