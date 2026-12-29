import itertools
import unittest

import torch
from torch.nn import functional as F

from inkling_duplex.grounded import Grounded


def batch():
    rng = torch.Generator().manual_seed(159)
    hidden = torch.randn(3, 10, 1024, generator=rng).half()
    lengths = torch.tensor([8, 9, 10])
    prior = torch.zeros(3, 10, dtype=torch.bool)
    current = torch.zeros_like(prior)
    prior[:, 1:4] = True
    prior[0, 2] = False
    current[:, 5:8] = True
    current[2, 9] = True
    cue = torch.tensor([0, 1, 2])
    return hidden, lengths, prior, current, cue


def reference(model, hidden, lengths, prior, current, cue):
    state = {name: p.detach().double() for name, p in model.named_parameters()}

    def read(tokens, query, value):
        normalized = F.rms_norm(tokens.double(), (1024,), eps=1e-6)
        evidence = normalized @ value
        if model.pooling == "mean":
            return evidence.mean()
        return torch.softmax(normalized @ query, dim=0) @ evidence

    outputs = []
    for sequence, size, first, last, code in zip(hidden, lengths, prior, current, cue, strict=True):
        first_tokens = sequence[:size][first[:size]]
        last_tokens = sequence[:size][last[:size]]
        history = state["bias"][0] + sum(
            state["mix"][code, i]
            * read(first_tokens, state["prior_query"][code, i], state["prior_value"][i])
            for i in range(4)
        )
        action, switch = (
            state["bias"][i + 1]
            + read(last_tokens, state["current_query"][i], state["current_value"][i])
            for i in range(2)
        )
        outputs.append(history * torch.sigmoid(-switch) + action * torch.sigmoid(switch))
    return torch.stack(outputs).float()


class GroundedTests(unittest.TestCase):
    def test_local_initialization_capacity_and_matched_control(self):
        before = torch.random.get_rng_state()
        model = Grounded(seed=17)
        control = Grounded(seed=17, pooling="mean")
        other = Grounded(seed=18)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 20495)
        self.assertEqual(model.pooling, "attention")
        self.assertEqual(control.pooling, "mean")
        for key, param in model.named_parameters():
            self.assertEqual(param.dtype, torch.float32)
            self.assertTrue(param.requires_grad)
            self.assertTrue(torch.equal(param, control.state_dict()[key]))
        self.assertFalse(torch.equal(model.prior_query, other.prior_query))
        for seed in (True, -1, 2**64, 1.0):
            with self.assertRaises(ValueError):
                Grounded(seed=seed)
        with self.assertRaises(ValueError):
            Grounded(seed=12, pooling="last")

    def test_ragged_scalar_reference_with_autocast_and_irrelevant_prefixes(self):
        inputs = batch()
        before = [x.clone() for x in inputs]
        for pooling in ("attention", "mean"):
            model = Grounded(seed=296311, pooling=pooling)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                actual = model(*inputs)
            self.assertEqual(actual.shape, (3,))
            self.assertEqual(actual.dtype, torch.float32)
            torch.testing.assert_close(actual, reference(model, *inputs), rtol=1e-5, atol=3e-6)
            hidden, lengths, prior, current, cue = inputs
            ignored = hidden.clone()
            ignored[~(prior | current)] = 65504
            self.assertTrue(torch.equal(model(ignored, *inputs[1:]), actual))
            for i, n in enumerate(lengths):
                single = model(
                    hidden[i:i+1, :n], lengths[i:i+1], prior[i:i+1, :n],
                    current[i:i+1, :n], cue[i:i+1],
                )
                torch.testing.assert_close(single, actual[i:i+1], rtol=1e-5, atol=3e-6)
        for old, new in zip(before, inputs, strict=True):
            self.assertTrue(torch.equal(old, new))

    @torch.no_grad()
    def test_reversals_no_cue_and_latest_request_can_all_change_direction(self):
        model = Grounded(seed=9)
        for p in model.parameters():
            p.zero_()
        model.prior_query[:, 0, 0] = torch.tensor([1.0, -1.0, 1.0])
        model.prior_value[0, 1] = 1
        model.mix[:, 0] = 1
        model.current_value[0, 2] = 1
        model.current_value[1, 3] = 1
        cases = list(itertools.product((-1, 1), (-1, 1), range(3), (-1, 0, 1)))
        hidden = torch.zeros(len(cases), 5, 1024, dtype=torch.float16)
        prior = torch.zeros(len(cases), 5, dtype=torch.bool)
        prior[:, 1:3] = True
        current = torch.zeros_like(prior)
        current[:, 4] = True
        labels, codes = [], []
        for index, (order, rule, cue, latest) in enumerate(cases):
            hidden[index, 1, :2] = torch.tensor([order, order * rule])
            hidden[index, 2] = -hidden[index, 1]
            hidden[index, 4, 2] = latest
            hidden[index, 4, 3] = 1 if latest else -1
            labels.append(latest or (rule if cue != 1 else -rule))
            codes.append(cue)
        args = hidden, torch.full((len(cases),), 5), prior, current, torch.tensor(codes)
        logits = model(*args)
        self.assertTrue((logits * torch.tensor(labels) > 1).all())
        model.prior_query[2, 0, 0] = -1
        altered = model(*args)
        changes = torch.tensor([code == 2 and latest == 0 for _, _, code, latest in cases])
        self.assertTrue(torch.equal((logits > 0) != (altered > 0), changes))

    def test_gradients_are_confined_to_head_and_queries_are_active_only_with_attention(self):
        hidden, *rest = batch()
        hidden.requires_grad_()
        for pooling in ("attention", "mean"):
            model = Grounded(seed=31, pooling=pooling)
            loss = F.binary_cross_entropy_with_logits(
                model(hidden, *rest), torch.tensor([1.0, 0.0, 1.0])
            )
            loss.backward()
            self.assertIsNone(hidden.grad)
            for name, p in model.named_parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(p.grad.isfinite().all())
                self.assertEqual(bool(p.grad.count_nonzero()), pooling == "attention" or "query" not in name)
            with torch.no_grad():
                model.prior_query.zero_()
                model.current_query.zero_()
            mean = Grounded.restore(model.export(), pooling="mean")
            torch.testing.assert_close(mean(hidden, *rest), model(hidden, *rest), rtol=1e-5, atol=3e-6)

    def test_frozen_inference_features_can_train_a_separate_reader(self):
        with torch.inference_mode():
            inputs = batch()
        model = Grounded(seed=6)
        model(*inputs).square().sum().backward()
        self.assertTrue(model.mix.grad.isfinite().all())
        self.assertTrue(model.mix.grad.count_nonzero())

    def test_export_reload_is_exact_isolated_and_validated(self):
        model = Grounded(seed=137)
        state = model.export()
        self.assertTrue(all(not p.requires_grad and p.device.type == "cpu" for p in state.values()))
        restored = Grounded.restore(state)
        state["bias"].fill_(float("nan"))
        self.assertTrue(torch.equal(model(*batch()), restored(*batch())))
        with self.assertRaises(ValueError):
            Grounded.restore(state)
        state = model.export()
        for bad in (
            state | {"target": torch.ones(1)},
            state | {"bias": state["bias"].half()},
            state | {"mix": state["mix"].T},
            {k: v for k, v in state.items() if k != "current_value"},
        ):
            with self.assertRaises(ValueError):
                Grounded.restore(bad)

    def test_rejects_malformed_underdetermined_or_leaking_masks_and_misaligned_inputs(self):
        hidden, lengths, prior, current, cue = inputs = batch()
        model = Grounded(seed=15)
        for index, invalid in (
            (0, hidden.float()), (0, hidden[..., :-1]), (0, hidden[:0]),
            (0, hidden.masked_fill(prior[..., None], float("inf"))),
            (1, lengths.int()), (1, lengths - 1), (1, lengths + 1), (1, lengths[:, None]),
            (2, prior.long()), (2, prior | current), (2, prior & False),
            (2, prior.roll(5, dims=1)), (3, current & False), (3, current[:, :-1]),
            (4, cue[:, None]), (4, cue - 1), (4, cue + 1), (4, cue.float()),
        ):
            with self.subTest(index=index, shape=invalid.shape), self.assertRaises(ValueError):
                model(*inputs[:index], invalid, *inputs[index+1:])
        with self.assertRaises(ValueError):
            model(hidden, lengths, current, prior, cue)
        with self.assertRaises(ValueError):
            model.half()(*inputs)
