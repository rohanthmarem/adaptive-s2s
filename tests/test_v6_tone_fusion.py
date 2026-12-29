import unittest
from unittest.mock import patch

import torch

from inkling_duplex.tone_readout import ToneReadout
from scripts.v6_tone_fusion import OUTPUTS, FusionEvaluator

if __package__:
    from .test_v6_tone_attention_eval import STOPS, SmallLM, adapter
else:
    from test_v6_tone_attention_eval import STOPS, SmallLM, adapter


def contextual():
    layer = ToneReadout(4, 8, 5, 51).eval().requires_grad_(False)
    layer.A.zero_()
    layer.A[0, 0] = 1
    layer.A[0, 2] = -0.125
    layer.A[1, 1] = 1
    layer.A[1, 2] = -0.5
    layer.b[0] = 0.25
    layer.G[:, 0] = torch.tensor([-2, 1, 2, 3])
    layer.G[:, 1] = torch.tensor([2, 1, 0, -3])
    layer.B[:, 0] = torch.tensor([0, 2, -2, 0.5, -0.25])
    layer.B[:, 1] = torch.tensor([-0.1, 0.05, 0.1, -0.2, 0.05])
    return layer


def dense(lm, attention, layer, support, ids, arm):
    view = attention.bind(lm, torch.arange(4))
    hidden = view.model(inputs_embeds=lm.embed(ids), use_cache=False).last_hidden_state
    logits = lm.head(hidden).double()
    if arm == "p40":
        return logits.log_softmax(-1)
    h = hidden.double()
    normalized = h / (h.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    features = torch.tanh(normalized @ layer.A.double().T + layer.b.double())
    gain = layer.G.double() - layer.G.double().mean(0)
    if arm == "shifted":
        gain = gain.roll(-1, 0)
    residual = (features * gain[:, None]) @ layer.B.double().T
    native = logits[..., support].softmax(-1)
    updated = (logits[..., support] + residual).softmax(-1)
    pool = (native * updated).sqrt()
    posterior = logits.softmax(-1)
    mass = posterior[..., support].sum(-1, keepdim=True)
    posterior[..., support] = mass * pool / pool.sum(-1, keepdim=True)
    return posterior.log()


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.lm = SmallLM()
        self.attention = adapter(self.lm, 1)
        self.readout = contextual()
        self.support = torch.tensor([3, 1, 2, 5, 4])
        self.prompt = torch.tensor([1, 2, -1, -1])
        self.targets = torch.tensor(
            [
                [6, 7, -1, -1, -1],
                [1, 6, 7, -1, -1],
                [1, 1, 2, 3, 7],
                [2, 3, 1, 7, -1],
            ]
        )

    def evaluator(self, **kwargs):
        settings = dict(stops=STOPS, cap=5, chunk=3, support=self.support)
        return FusionEvaluator(self.lm, self.attention, self.readout, **(settings | kwargs))

    def reference(self, ids, arm):
        return dense(self.lm, self.attention, self.readout, self.support, ids, arm)

    def test_teacher_matches_full_probability_pool_in_supplied_order_through_eos(self):
        self.assertEqual(OUTPUTS, ("fusion", "shifted", "p40"))
        targets = self.targets[[2, 0, 3, 1]]
        saved = targets.clone()
        scores = self.evaluator().score(self.prompt, targets)
        self.assertEqual(tuple(scores), OUTPUTS)
        self.assertTrue(torch.equal(targets, saved))
        self.assertEqual(self.lm.model.calls, [(4, n, False, False) for n in (6, 3, 5, 4)])
        self.assertEqual(sum(n for n, _ in self.lm.head.shapes), 4 * 14)
        self.assertTrue(all(0 < n <= 3 for n, _ in self.lm.head.shapes))
        for arm, result in scores.items():
            expected = torch.zeros(4, 4, 5, dtype=torch.float32)
            for column, answer in enumerate(targets):
                gold = answer[answer >= 0]
                ids = torch.cat((self.prompt[:2], gold[:-1])).repeat(4, 1)
                logp = self.reference(ids, arm)[:, 1:]
                values = logp.gather(2, gold[None, :, None].expand(4, -1, 1))
                expected[:, column, :len(gold)] = values.squeeze(-1)
            torch.testing.assert_close(result, expected, atol=5e-6, rtol=2e-6)
            self.assertTrue((result[:, targets == -1] == 0).all())
            self.assertTrue((result[:, targets == 7] < 0).all())
            unaffected = (targets == 6) | (targets == 7)
            self.assertTrue(torch.equal(result[:, unaffected], scores["p40"][:, unaffected]))
        self.assertFalse(torch.equal(scores["fusion"], scores["shifted"]))
        self.assertFalse(torch.equal(scores["fusion"], scores["p40"]))

    def test_greedy_matches_independent_full_prefix_after_arm_divergence_and_reset(self):
        original = self.lm.model.layers[19].self_attn.v_proj
        evaluator = self.evaluator()
        generated = evaluator.greedy(self.prompt)
        self.assertEqual(tuple(generated), OUTPUTS)
        self.assertEqual(self.lm.model.calls, [(12, 2, True, False)] + [(12, 1, True, True)] * 4)
        self.assertTrue(all(0 < n <= 3 for n, _ in self.lm.head.shapes))
        self.assertEqual(sum(n for n, _ in self.lm.head.shapes), 12 * 5)
        self.assertIs(self.lm.model.layers[19].self_attn.v_proj, original)
        self.assertNotEqual(generated["fusion"][0, 0], generated["p40"][0, 0])
        self.assertNotEqual(generated["fusion"][0, 0], generated["shifted"][0, 0])
        for arm, result in generated.items():
            ids = self.prompt[:2].repeat(4, 1)
            expected = torch.full((4, 5), -1, dtype=torch.long)
            done = torch.zeros(4, dtype=torch.bool)
            for position in range(5):
                token = self.reference(ids, arm)[:, -1].argmax(-1)
                expected[~done, position] = token[~done]
                done |= torch.isin(token, torch.tensor(STOPS))
                ids = torch.cat((ids, token[:, None]), dim=1)
            self.assertTrue(torch.equal(result, expected))
        evaluator.score(self.prompt, self.targets)
        self.lm.model.calls.clear()
        replay = evaluator.greedy(self.prompt)
        self.assertEqual(self.lm.model.calls[0], (12, 2, True, False))
        for arm in OUTPUTS:
            self.assertTrue(torch.equal(replay[arm], generated[arm]))

    def test_zero_readout_and_constant_support_bias_are_identity_including_ties(self):
        for constant in (0.0, 4.0):
            self.readout.B.fill_(constant)
            evaluator = self.evaluator(chunk=1)
            scores = evaluator.score(self.prompt, self.targets)
            greedy = evaluator.greedy(self.prompt)
            ties = evaluator.greedy(torch.tensor([0]))
            for arm in OUTPUTS:
                torch.testing.assert_close(scores[arm], scores["p40"], rtol=0, atol=0)
                self.assertTrue(torch.equal(greedy[arm], greedy["p40"]))
                self.assertTrue((ties[arm] == 0).all())

    def test_all_lexical_first_choices_conserve_support_and_complement_mass(self):
        evaluator = self.evaluator(cap=2)
        low = evaluator.score(self.prompt, torch.tensor([[0, 7], [1, 7], [2, 7], [3, 7]]))
        high = evaluator.score(self.prompt, torch.tensor([[4, 7], [5, 7], [6, 7], [0, 7]]))
        posterior = {
            arm: torch.cat((low[arm][:, :, 0], high[arm][:, :3, 0]), dim=1).double().exp()
            for arm in OUTPUTS
        }
        raw = posterior["p40"]
        for arm in ("fusion", "shifted"):
            corrected = posterior[arm]
            self.assertFalse(torch.equal(corrected, raw))
            self.assertTrue(torch.equal(corrected[:, [0, 6]], raw[:, [0, 6]]))
            torch.testing.assert_close(
                corrected[:, self.support].sum(1),
                raw[:, self.support].sum(1),
                rtol=1e-6,
                atol=1e-7,
            )

    def test_stop_at_first_decision_retained_for_both_terminal_ids(self):
        self.readout.B.mul_(0.25)
        evaluator = self.evaluator(chunk=64)
        for stop in STOPS:
            self.lm.model.calls.clear()
            result = evaluator.greedy(torch.tensor([stop, -1]))
            self.assertEqual(self.lm.model.calls, [(12, 1, True, False)])
            for emitted in result.values():
                self.assertTrue((emitted[:, 0] == stop).all())
                self.assertTrue((emitted[:, 1:] == -1).all())

    def test_target_suffix_does_not_change_first_prediction_and_columns_commute(self):
        evaluator = self.evaluator(chunk=7)
        scores = evaluator.score(self.prompt, self.targets)
        order = [1, 3, 0, 2]
        permuted = evaluator.score(self.prompt, self.targets[order])
        for arm in OUTPUTS:
            torch.testing.assert_close(scores[arm][:, 1, 0], scores[arm][:, 2, 0])
            torch.testing.assert_close(scores[arm][:, order], permuted[arm])

    def test_bad_inputs_fail_before_decoding(self):
        for params in (
            {"chunk": 0},
            {"chunk": 65},
            {"cap": 193},
            {"cap": True},
            {"stops": (7, 7)},
            {"support": self.support.float()},
            {"support": self.support[:-1]},
            {"support": torch.tensor([1, 1, 2, 3, 4])},
            {"support": torch.tensor([1, 2, 3, 4, 7])},
            {"support": torch.tensor([1, 2, 3, 4, 8])},
            {"support": torch.tensor([1, 2, 3, 4, -1])},
        ):
            with self.assertRaises(ValueError):
                self.evaluator(**params)
        evaluator = self.evaluator()
        for prompt in (
            self.prompt[None], self.prompt[:0], self.prompt.float(), torch.tensor([1, -1, 3])
        ):
            with self.assertRaises(ValueError):
                evaluator.greedy(prompt)
            with self.assertRaises(ValueError):
                evaluator.score(prompt, self.targets)
        for position, token in ((0, 7), (1, 8), (1, 1), (0, -1), (0, 9), (2, -2)):
            invalid = self.targets.clone()
            invalid[0, position] = token
            with self.assertRaises(ValueError):
                evaluator.score(self.prompt, invalid)
        for invalid in (self.targets[:3], self.targets.float(), self.targets[:, :4]):
            with self.assertRaises(ValueError):
                evaluator.score(self.prompt, invalid)
        self.assertFalse(self.lm.model.calls)

    def test_unfrozen_or_wrong_readout_and_bad_attention_rejected(self):
        for layer in (self.attention, self.readout):
            layer.train()
            with self.assertRaises(ValueError):
                self.evaluator()
            layer.eval().requires_grad_(True)
            with self.assertRaises(ValueError):
                self.evaluator()
            layer.requires_grad_(False)
        self.readout.static = True
        with self.assertRaises(ValueError):
            self.evaluator()
        self.readout.static = False
        self.readout.G[0, 0] = torch.nan
        with self.assertRaises(ValueError):
            self.evaluator()

    def test_misaligned_causal_states_and_truncated_heads_are_rejected(self):
        evaluator = self.evaluator()
        forward = type(self.lm.model).forward

        def missing_prefill(model, **kwargs):
            out = forward(model, **kwargs)
            out.last_hidden_state = out.last_hidden_state[:, 1:]
            return out

        with patch.object(type(self.lm.model), "forward", missing_prefill):
            with self.assertRaises(ValueError):
                evaluator.score(self.prompt, self.targets)
            with self.assertRaises(ValueError):
                evaluator.greedy(self.prompt)
        native = self.lm.head.forward
        with patch.object(self.lm.head, "forward", lambda x: native(x)[:, :-1]):
            with self.assertRaises(ValueError):
                evaluator.score(self.prompt, self.targets)
            with self.assertRaises(ValueError):
                evaluator.greedy(self.prompt)

    def test_nonfinite_full_logits_or_missing_cache_never_return_a_partial_result(self):
        evaluator = self.evaluator()
        forward = type(self.lm.model).forward

        def no_cache(model, **kwargs):
            out = forward(model, **kwargs)
            out.cache = None
            return out

        with patch.object(type(self.lm.model), "forward", no_cache):
            with self.assertRaises(ValueError):
                evaluator.greedy(self.prompt)
        self.lm.head.weight[6].fill_(torch.nan)
        with self.assertRaises(ValueError):
            evaluator.greedy(self.prompt)
        with self.assertRaises(ValueError):
            evaluator.score(self.prompt, self.targets)
