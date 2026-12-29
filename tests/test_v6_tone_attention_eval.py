import unittest
from types import SimpleNamespace

import torch
from torch import nn

from inkling_duplex.tone_attention import ToneAttention
from scripts.v6_tone_attention_eval import OUTPUTS, AttentionEvaluator


STOPS = (7, 8)


class ObservedLinear(nn.Linear):
    def __init__(self, width):
        super().__init__(4, width, bias=False)
        self.shapes = []
        with torch.no_grad():
            self.weight.copy_(torch.eye(width, 4))

    def forward(self, x):
        self.shapes.append(tuple(x.shape))
        return super().forward(x)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Module() for _ in range(24))
        self.calls = []
        for i in (19, 23):
            block = self.layers[i]
            block.block_type = "full_attention"
            block.self_attn = nn.Module()
            block.self_attn.v_proj = ObservedLinear(4)
            block.self_attn.o_proj = ObservedLinear(4)

    def forward(self, *, inputs_embeds, use_cache, cache=None):
        x = inputs_embeds
        self.calls.append((x.size(0), x.size(1), use_cache, cache is not None))
        updated = {}
        for i in (19, 23):
            attention = self.layers[i].self_attn
            values = attention.v_proj(x).cumsum(1)
            if cache is not None:
                values = values + cache[i]
            updated[i] = values[:, -1:]
            x = attention.o_proj(values)
        return SimpleNamespace(last_hidden_state=x, cache=updated if use_cache else None)


class SmallLM(nn.Module):
    def __init__(self):
        super().__init__()
        table = torch.zeros(9, 4)
        table[[1, 2, 7, 3]] = torch.eye(4)
        table[8, 2] = -1
        self.embed = nn.Embedding.from_pretrained(table)
        with torch.random.fork_rng(devices=[]):
            self.head = ObservedLinear(9)
            self.model = Decoder()
        self.half()
        self.head.weight = self.embed.weight
        self.eval().requires_grad_(False)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head


def adapter(lm, scale):
    layer = ToneAttention(lm).eval().requires_grad_(False)
    for name, p in layer.projections.items():
        p.A.zero_()[0, 0] = 1
        p.G.zero_()[:, 0] = torch.tensor([-1, -0.5, 0.5, 1])
        if name == "19_v_proj":
            p.B[2, 0] = scale
        else:
            p.B[3, 0] = scale / 16
    return layer


def direct(lm, adapters, arm, ids, prompt_length):
    view = lm
    if arm != "zero":
        mask = torch.ones_like(ids, dtype=torch.bool)
        if arm == "shared":
            mask.fill_(False)
        if arm == "final_only":
            mask[:, : prompt_length - 1] = False
        layer = adapters["context" if arm == "final_only" else arm]
        view = layer.bind(lm, torch.arange(4), mask)
    output = view.model(inputs_embeds=lm.embed(ids), use_cache=False)
    return lm.head(output.last_hidden_state).float()


def recompute(lm, adapters, arm, prompt, cap):
    current = prompt.repeat(4, 1)
    emitted = torch.full((4, cap), -1)
    done = torch.zeros(4, dtype=torch.bool)
    for t in range(cap):
        token = direct(lm, adapters, arm, current, len(prompt))[:, -1].argmax(-1)
        emitted[~done, t] = token[~done]
        done |= torch.isin(token, torch.tensor(STOPS))
        current = torch.cat((current, token[:, None]), dim=1)
    return emitted


class AttentionEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.lm = SmallLM()
        self.adapters = {
            "shared": adapter(self.lm, 0.5),
            "shuffled": adapter(self.lm, -1),
            "context": adapter(self.lm, 1),
        }
        self.evaluator = AttentionEvaluator(self.lm, self.adapters, stops=STOPS, cap=5, chunk=7)
        self.prompt = torch.tensor([1, 2, -1, -1])
        self.answers = torch.tensor(
            [[3, 7, -1, -1, -1], [1, 2, 7, -1, -1], [1, 1, 2, 3, 7], [2, 3, 1, 7, -1]]
        )

    def test_one_physical_batch_per_token_matches_independent_uncached_decoding(self):
        generated = self.evaluator.greedy(self.prompt)
        self.assertEqual(tuple(generated), OUTPUTS)
        self.assertEqual(self.lm.model.calls, [(17, 2, True, False)] + [(17, 1, True, True)] * 4)
        self.assertEqual(self.lm.head.shapes, [(17, 4)] * 5)
        for i in (19, 23):
            attention = self.lm.model.layers[i].self_attn
            for base in (attention.v_proj, attention.o_proj):
                self.assertEqual(base.shapes, [(17, 2, 4)] + [(17, 1, 4)] * 4)
        for arm, result in generated.items():
            expected = recompute(self.lm, self.adapters, arm, self.prompt[:2], 5)
            torch.testing.assert_close(result, expected, atol=0, rtol=0)
        self.assertEqual(generated["context"][3].tolist(), [7, -1, -1, -1, -1])
        self.assertEqual(generated["shuffled"][3].tolist(), [8, -1, -1, -1, -1])
        self.assertEqual(generated["final_only"][3].tolist(), [1, 7, -1, -1, -1])
        self.assertEqual(generated["context"][0].tolist(), [1] * 5)
        self.assertTrue((generated["zero"] == 1).all())
        self.assertTrue(torch.equal(generated["shared"], generated["shared"][:1].expand(4, -1)))

    def test_teacher_matches_dense_logp_in_supplied_order_including_stop(self):
        answers = self.answers[[2, 0, 3, 1]]
        saved = answers.clone()
        scores = self.evaluator.score(self.prompt, answers)
        self.assertTrue(torch.equal(answers, saved))
        self.assertEqual(tuple(scores), OUTPUTS)
        self.assertEqual(self.lm.model.calls, [(17, t, False, False) for t in (6, 3, 5, 4)])
        self.assertEqual(sum(n for n, _ in self.lm.head.shapes), 17 * 14)
        self.assertTrue(all(0 < n <= 7 for n, _ in self.lm.head.shapes))
        for arm, result in scores.items():
            expected = torch.zeros(4, 4, 5)
            for j, answer in enumerate(answers):
                valid = answer[answer >= 0]
                ids = torch.cat((self.prompt[:2], valid[:-1])).repeat(4, 1)
                logits = direct(self.lm, self.adapters, arm, ids, 2)[:, 1:]
                terms = logits.log_softmax(-1).gather(2, valid[None, :, None].expand(4, -1, 1))
                expected[:, j, : len(valid)] = terms.squeeze(-1)
            torch.testing.assert_close(result, expected)
        self.assertFalse(torch.equal(scores["context"], scores["final_only"]))
        self.assertFalse(torch.equal(scores["context"][0], scores["context"][3]))
        self.assertFalse(torch.equal(scores["shared"], scores["zero"]))
        self.assertTrue(torch.equal(scores["zero"], scores["zero"][:1].expand_as(scores["zero"])))

    def test_short_prompt_has_no_ablated_prefix_and_new_cache(self):
        self.evaluator.greedy(self.prompt)
        self.lm.model.calls.clear()
        q = torch.tensor([1])
        result = self.evaluator.greedy(q)
        self.assertEqual(self.lm.model.calls[0], (17, 1, True, False))
        self.assertTrue(torch.equal(result["context"], result["final_only"]))
        scores = self.evaluator.score(q, self.answers)
        torch.testing.assert_close(scores["context"], scores["final_only"])

    def test_all_rows_stop_at_first_position_with_default_capacity(self):
        evaluator = AttentionEvaluator(self.lm, self.adapters, stops=STOPS)
        generated = evaluator.greedy(torch.tensor([8, -1]))
        self.assertEqual(self.lm.model.calls, [(17, 1, True, False)])
        expected = torch.full((4, 192), -1, dtype=torch.long)
        expected[:, 0] = 8
        for result in generated.values():
            torch.testing.assert_close(result, expected, atol=0, rtol=0)

    def test_reject_invalid_prompts_targets_and_settings_before_forward(self):
        for q in (self.prompt[None], self.prompt.float(), self.prompt[:0], torch.tensor([1, -1, 2])):
            with self.assertRaises(ValueError):
                self.evaluator.greedy(q)
        for pos, token in ((0, 7), (1, 8), (1, 1), (0, -1), (0, 9), (2, -2)):
            targets = self.answers.clone()
            targets[0, pos] = token
            with self.assertRaises(ValueError):
                self.evaluator.score(self.prompt, targets)
        with self.assertRaises(ValueError):
            self.evaluator.score(self.prompt, self.answers[:3])
        for bad in ({"cap": 0}, {"chunk": 65}, {"chunk": 0}, {"stops": (7, 7)}):
            with self.assertRaises(ValueError):
                AttentionEvaluator(self.lm, self.adapters, **({"stops": STOPS} | bad))
        self.adapters["context"].requires_grad_(True)
        with self.assertRaises(ValueError):
            AttentionEvaluator(self.lm, self.adapters, stops=STOPS)
        self.assertEqual(self.lm.model.calls, [])

    def test_nonfinite_backbone_scores_are_rejected(self):
        self.lm.head.weight[0].fill_(torch.nan)
        with self.assertRaises(ValueError):
            self.evaluator.greedy(self.prompt)
        with self.assertRaises(ValueError):
            self.evaluator.score(self.prompt, self.answers)
