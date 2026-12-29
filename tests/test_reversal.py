import io
import math
import unittest
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from inkling_duplex.reversal import Reversal, dpo, score


STOPS = (2, 0)
PROMPT = torch.tensor([3, 12, 2, 4, 10, 11])
REPLIES = torch.tensor([[7, 9, 2, -1, -1], [7, 8, 17, 14, 2]])


def tiny():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(83)
        config = Qwen3_5TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=24,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            layer_types=["full_attention"] * 22 + ["linear_attention", "full_attention"],
            tie_word_embeddings=True,
            pad_token_id=0,
            eos_token_id=2,
        )
        return Qwen3_5ForCausalLM(config).eval().requires_grad_(False)


def active(lm):
    adapter = Reversal(lm, seed=9)
    with torch.no_grad():
        for branch in adapter.branches.values():
            values = torch.arange(branch.b.numel()).reshape_as(branch.b)
            branch.b.copy_(values.sin() * 0.3)
    return adapter


def stamp(model):
    return [(k, id(p), p._version, p.requires_grad, p.grad) for k, p in model.named_parameters()]


def independent_tokens(model, reply):
    valid = reply[reply >= 0]
    ids = torch.cat((PROMPT, valid[:-1]))
    logits = model(input_ids=ids[None], use_cache=False).logits[0, len(PROMPT) - 1 :]
    return logits.float().log_softmax(-1)[torch.arange(len(valid)), valid]


class ReversalTests(unittest.TestCase):
    def test_production_capacity_with_only_two_full_sized_projections(self):
        lm = tiny()
        embed = nn.Embedding(64, 1024)
        head = nn.Linear(1024, 64, bias=False)
        head.weight = embed.weight
        lm.set_input_embeddings(embed)
        lm.set_output_embeddings(head)
        for i in (22, 23):
            lm.model.layers[i].mlp.down_proj = nn.Linear(3584, 1024, bias=False)
        adapter = Reversal(lm.half().eval().requires_grad_(False), seed=7)
        self.assertEqual(sum(p.numel() for p in adapter.parameters()), 36864)
        self.assertTrue(
            all(p.requires_grad and p.dtype == torch.float32 for p in adapter.parameters())
        )

    @torch.no_grad()
    def test_fp32_residual_is_added_before_rounding_to_backbone_dtype(self):
        lm = tiny().half()
        base = lm.model.layers[22].mlp.down_proj
        base.weight.zero_()[0, 0] = 1
        layer = Reversal(lm, seed=7)
        branch = layer.branches["22"]
        branch.a.zero_()[0, 0] = 1
        branch.b[0, 0] = 2**-13 - 1
        down = layer.bind(lm).model.layers[22].mlp.down_proj
        got = down(torch.ones(1, 1, 64, dtype=torch.float16))
        self.assertEqual(got.dtype, torch.float16)
        self.assertEqual(got[0, 0, 0].item(), 2**-13)

    def test_local_seed_zero_identity_and_first_step_coverage(self):
        lm = tiny()
        original = stamp(lm)
        rng = torch.random.get_rng_state()
        layer = Reversal(lm, seed=37)
        again = Reversal(lm, seed=37)
        other = Reversal(lm, seed=38)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(set(layer.branches), {"22", "23"})
        self.assertEqual(sum(p.numel() for p in layer.parameters()), 2 * 4 * (32 + 64))
        for k, branch in layer.branches.items():
            self.assertTrue(torch.equal(branch.a, again.branches[k].a))
            self.assertFalse(torch.equal(branch.a, other.branches[k].a))
            self.assertFalse(branch.b.count_nonzero())
        view = layer.bind(lm)
        native = independent_tokens(lm, REPLIES[0])
        self.assertTrue(torch.equal(native, independent_tokens(view, REPLIES[0])))
        loss = score(view, PROMPT, REPLIES[:1], stops=STOPS).ce
        loss.backward()
        for branch in layer.branches.values():
            self.assertFalse(branch.a.grad.count_nonzero())
            self.assertTrue(branch.b.grad.count_nonzero())
            with torch.no_grad():
                branch.b.sub_(branch.b.grad)
        layer.zero_grad(set_to_none=True)
        score(view, PROMPT, REPLIES[:1], stops=STOPS).ce.backward()
        for p in layer.parameters():
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.count_nonzero())
        self.assertEqual(stamp(lm), original)

    @torch.no_grad()
    def test_isolated_view_true_bypass_and_independent_reload(self):
        lm = tiny()
        original = stamp(lm)
        native = independent_tokens(lm, REPLIES[0])
        adapter = active(lm)
        view = adapter.bind(lm)
        self.assertIs(view.get_input_embeddings().weight, lm.get_output_embeddings().weight)
        self.assertIs(view.get_output_embeddings(), lm.get_output_embeddings())
        self.assertIs(adapter.bind(lm, enabled=False), lm)
        self.assertIs(view.model.layers[21], lm.model.layers[21])
        self.assertIs(view.model.layers[23].self_attn, lm.model.layers[23].self_attn)
        expected = independent_tokens(view, REPLIES[0])
        self.assertFalse(torch.equal(expected, native))
        with self.assertRaises(ValueError):
            adapter.bind(view)
        state = adapter.export()
        self.assertEqual(set(state), {f"branches.{i}.{k}" for i in (22, 23) for k in ("a", "b")})
        stream = io.BytesIO()
        torch.save(state, stream)
        stream.seek(0)
        restored = Reversal.restore(lm, torch.load(stream, weights_only=True))
        for p in adapter.parameters():
            p.zero_()
        self.assertTrue(torch.equal(independent_tokens(view, REPLIES[0]), native))
        self.assertTrue(torch.equal(independent_tokens(restored.bind(lm), REPLIES[0]), expected))
        fresh = Reversal.restore(lm, state).bind(lm)
        self.assertTrue(torch.equal(independent_tokens(fresh, REPLIES[0]), expected))
        self.assertEqual(stamp(lm), original)
        self.assertTrue(torch.equal(independent_tokens(lm, REPLIES[0]), native))

    @torch.no_grad()
    def test_incremental_native_cache_matches_uncached_greedy_after_reload(self):
        lm = tiny()
        layer = active(lm)
        runs = []
        for model in (
            lm,
            Reversal(lm, seed=8).bind(lm),
            layer.bind(lm),
            Reversal.restore(lm, layer.export()).bind(lm),
        ):
            ids = PROMPT[None]
            cache = None
            steps = []
            for _ in range(4):
                current = ids if cache is None else ids[:, -1:]
                out = model.model(
                    inputs_embeds=model.get_input_embeddings()(current), cache=cache, use_cache=True
                )
                cache = out.cache
                self.assertIsNotNone(cache)
                got = model.get_output_embeddings()(out.last_hidden_state[:, -1])
                want = model(input_ids=ids, use_cache=False).logits[:, -1]
                torch.testing.assert_close(got, want, rtol=2e-4, atol=2e-5)
                self.assertTrue(torch.equal(got.argmax(-1), want.argmax(-1)))
                steps.append(got)
                ids = torch.cat((ids, got.argmax(-1, keepdim=True)), 1)
            runs.append(torch.cat(steps))
        self.assertTrue(torch.equal(runs[0], runs[1]))
        self.assertTrue(torch.equal(runs[2], runs[3]))
        self.assertFalse(torch.equal(runs[0], runs[2]))

    def test_dense_full_vocab_mask_eos_and_preference_gradients(self):
        lm = tiny()
        adapter = active(lm)
        view = adapter.bind(lm)
        with torch.no_grad():
            reference = score(lm, PROMPT, REPLIES, stops=STOPS)
        prompt = F.pad(PROMPT, (0, 1), value=-1)
        replies = F.pad(REPLIES, (0, 2), value=-1)
        scored = score(view, prompt, replies, stops=STOPS, chunk=2)
        gold = [independent_tokens(view, reply) for reply in REPLIES]
        baseline = [independent_tokens(lm, reply) for reply in REPLIES]
        self.assertTrue(torch.equal(scored.mask, REPLIES >= 0))
        self.assertFalse(scored.token_logp[~scored.mask].count_nonzero())
        torch.testing.assert_close(scored.token_logp[scored.mask], torch.cat(gold))
        torch.testing.assert_close(scored.logp, torch.stack([row.sum() for row in gold]))
        torch.testing.assert_close(scored.ce, -gold[0].mean())
        delta = [(a.sum() - b.sum()) for a, b in zip(gold, baseline, strict=True)]
        expected = -F.logsigmoid(0.1 * (delta[0] - delta[1]))
        actual = dpo(scored, reference)
        torch.testing.assert_close(actual, expected)
        params = tuple(adapter.parameters())
        dense = torch.autograd.grad(expected - gold[0].mean(), params)
        chunked = torch.autograd.grad(actual + scored.ce, params)
        for a, b in zip(dense, chunked, strict=True):
            torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-6)
        self.assertTrue(all(p.grad is None for p in lm.parameters()))

    def test_reference_pair_order_sign_and_causal_prefix(self):
        lm = tiny()
        model = active(lm).bind(lm)
        with torch.no_grad():
            ref = score(model, PROMPT, REPLIES, stops=STOPS)
        policy = score(model, PROMPT, REPLIES, stops=STOPS)
        loss = dpo(policy, ref)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        grad = torch.autograd.grad(loss, policy.token_logp)[0]
        torch.testing.assert_close(grad, torch.tensor([[-0.05], [0.05]]) * policy.mask)
        changed = REPLIES.clone()
        changed[1, 2:4] = torch.tensor([40, 43])
        altered = score(model, PROMPT, changed, stops=STOPS)
        torch.testing.assert_close(policy.token_logp[0], altered.token_logp[0])
        torch.testing.assert_close(policy.token_logp[1, :2], altered.token_logp[1, :2])
        for candidate in (
            altered,
            score(model, PROMPT.flip(0), REPLIES, stops=STOPS),
            score(model, PROMPT, REPLIES.flip(0), stops=STOPS),
            score(model, PROMPT, REPLIES[:1], stops=STOPS),
        ):
            with self.assertRaises(ValueError):
                dpo(candidate, ref)
        with self.assertRaises(ValueError):
            dpo(policy, policy)
        with self.assertRaises(ValueError):
            dpo(policy, replace(ref, token_logp=ref.token_logp * float("nan")))
        duplicate = REPLIES[0].expand(2, -1)
        with torch.no_grad():
            duplicate_ref = score(lm, PROMPT, duplicate, stops=STOPS)
        with self.assertRaises(ValueError):
            dpo(score(model, PROMPT, duplicate, stops=STOPS), duplicate_ref)

    def test_rejects_unfrozen_misaligned_or_corrupt_state(self):
        lm = tiny()
        for seed in (True, -1, 2**64, 1.0):
            with self.assertRaises(ValueError):
                Reversal(lm, seed=seed)
        with self.assertRaises(ValueError):
            Reversal(lm.train(), seed=1)
        with self.assertRaises(ValueError):
            Reversal(lm.eval().requires_grad_(True), seed=1)
        layer = active(lm.requires_grad_(False))
        state = layer.export()
        key = next(iter(state))
        for bad in (state[key].T, state[key].half(), state[key] * float("nan")):
            with self.assertRaises(ValueError):
                Reversal.restore(lm, state | {key: bad})
        for bad in ({}, state | {"other": state[key]}):
            with self.assertRaises(ValueError):
                Reversal.restore(lm, bad)
        poisoned = Reversal.restore(lm, state)
        with torch.no_grad():
            next(poisoned.parameters()).fill_(torch.inf)
        with self.assertRaises(ValueError):
            poisoned.bind(lm)
        self.assertIs(poisoned.bind(lm, enabled=False), lm)
        lm.model.layers[23].mlp.down_proj = lm.model.layers[22].mlp.down_proj
        with self.assertRaises(ValueError):
            layer.bind(lm)
        lm = tiny()
        weight = lm.get_input_embeddings().weight.clone()
        lm.get_output_embeddings().weight = nn.Parameter(weight, requires_grad=False)
        with self.assertRaises(ValueError):
            Reversal(lm, seed=1)

    def test_rejects_bad_padding_eos_ids_and_dimensions(self):
        lm = tiny()
        holes = torch.tensor([1, -1, 1])
        for prompt in (PROMPT[:0], PROMPT.float(), PROMPT[None], holes, PROMPT + 64):
            with self.assertRaises(ValueError):
                score(lm, prompt, REPLIES, stops=STOPS)
        for y in (REPLIES[0], REPLIES[:0], REPLIES.repeat(2, 1), REPLIES.double()):
            with self.assertRaises(ValueError):
                score(lm, PROMPT, y, stops=STOPS)
        for row in ([2], [3, 4], [7, 0], [0, 2], [7, 2, 2], [7, -1, 2], [-2, 2], [64, 2], [-1]):
            with self.assertRaises(ValueError):
                score(lm, PROMPT, torch.tensor([row]), stops=STOPS)
        for stops in ((2, 2), (64, 0), (2, False), (2,)):
            with self.assertRaises(ValueError):
                score(lm, PROMPT, REPLIES, stops=stops)
        for chunk in (0, 1.5, 65, True):
            with self.assertRaises(ValueError):
                score(lm, PROMPT, REPLIES, stops=STOPS, chunk=chunk)
