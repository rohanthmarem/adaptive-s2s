import math
import unittest
from itertools import permutations

import torch
from torch.nn import functional as F

from inkling_duplex import tone_readout as tr


def reference_rows(dtype):
    full = torch.tensor(
        [
            [3, -1, 0, 1, 2],
            [-2, 0, 4, 1, -1],
            [1, -3, -2, 1, 2],
            [0, -1, 3, -2, 1],
            [1, 0, -2, 2, 1],
        ],
        dtype=dtype,
    )
    support = torch.tensor([4, 0, 3])
    cache = (
        full[:, support],
        full[:, [1, 2]].float().logsumexp(1),
        full.diagonal().float(),
        torch.tensor([1, -1, -1, 2, 0]),
    )
    return full, support, cache


class ToneReadoutTests(unittest.TestCase):
    def test_local_seed_zero_identity_and_matched_initialization(self):
        state = torch.random.get_rng_state()
        layer = tr.ToneReadout(3, 2, 5, 1783)
        static = tr.ToneReadout(3, 2, 5, 1783, static=True)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(sum(p.numel() for p in layer.parameters()), 2 * (3 + 5 + 5))
        rng = torch.Generator().manual_seed(1783)
        torch.testing.assert_close(layer.A, torch.randn(2, 3, generator=rng) / math.sqrt(3))
        torch.testing.assert_close(layer.G, torch.randn(4, 2, generator=rng) / math.sqrt(2))
        for p, q in zip(layer.parameters(), static.parameters(), strict=True):
            self.assertEqual(p.dtype, torch.float32)
            self.assertTrue(torch.equal(p, q))
        self.assertFalse(torch.equal(layer.A, tr.ToneReadout(3, 2, 5, 1784).A))
        self.assertEqual(layer.b.count_nonzero(), 0)
        self.assertEqual(layer.B.count_nonzero(), 0)
        actual = layer(torch.ones(2, 3, dtype=torch.float16))
        self.assertTrue(torch.equal(actual, torch.zeros(2, 4, 5)))

    def test_per_row_formula_centering_and_static_control(self):
        x = torch.tensor([[0, 0, 0], [0.001, 0, 0], [-2, 5, 1]], dtype=torch.float16)
        for static in (False, True):
            layer = tr.ToneReadout(3, 2, 4, 9, static=static)
            with torch.no_grad():
                layer.B.copy_(torch.arange(8).view(4, 2) / 4)
                layer.b.copy_(torch.tensor([0.25, -0.5]))
            layer.validate(x)
            expected = []
            rows = torch.ones_like(x).float() if static else x.float()
            for row in rows:
                normalized = row / (row.square().mean() + 1e-6).sqrt()
                features = torch.tanh(layer.A @ normalized + layer.b)
                values = [layer.B @ ((g - layer.G.mean(0)) * features) for g in layer.G]
                expected.append(torch.stack(values))
            with torch.autocast("cpu", dtype=torch.bfloat16):
                actual = layer(x)
            torch.testing.assert_close(actual, torch.stack(expected))
            torch.testing.assert_close(actual.sum(1), torch.zeros(3, 4), atol=1e-6, rtol=0)
            self.assertEqual(torch.equal(actual[0], actual[1]), static)

    def test_every_gold_and_code_matches_dense_log_softmax_and_gradient(self):
        for dtype in (torch.float16, torch.float32):
            full, support, cache = reference_rows(dtype)
            for scale in (0.0, 1.0):
                delta = (scale * torch.arange(60).view(5, 4, 3).cos()).requires_grad_()
                tr.validate_logp(delta, *cache)
                exact = tr.logp(delta, *cache)
                scattered = delta.double() @ F.one_hot(support, 5).double()
                dense = F.log_softmax(full.double()[:, None] + scattered, dim=-1)
                reference = torch.stack([dense[i, :, i] for i in range(5)]).float()
                torch.testing.assert_close(exact, reference)
                weights = torch.arange(20).view(5, 4).float() / 20 + 0.1
                g1 = torch.autograd.grad(exact, delta, weights)[0]
                g2 = torch.autograd.grad(reference, delta, weights)[0]
                torch.testing.assert_close(g1, g2)

    def test_omitted_mass_survives_a_dominant_support_logit(self):
        delta = torch.full((1, 4, 1), -200.0)
        lp = tr.logp(
            delta, torch.tensor([[200.0]]), torch.zeros(1), torch.zeros(1), torch.tensor([-1])
        )
        torch.testing.assert_close(lp, torch.full((1, 4), -math.log(2)))

    def test_zero_start_has_a_gradient_through_the_full_grid(self):
        layer = tr.ToneReadout(2, 3, 3, 409)
        x = torch.tensor([[1.0, 2], [0, -1], [-1, 3], [2, -1]])
        cache = tuple(t[:4] for t in reference_rows(torch.float32)[2])
        for updated in (False, True):
            scores = tr.logp(layer(x), *cache).T.unsqueeze(0)
            loss = tr.assignment_loss(scores, 1.0, 0.1)
            loss.backward()
            for name, param in layer.named_parameters():
                self.assertTrue(torch.isfinite(param.grad).all())
                self.assertEqual(bool(param.grad.count_nonzero()), updated or name == "B")
            with torch.no_grad():
                layer.B.sub_(layer.B.grad)
            layer.zero_grad(set_to_none=True)

    def test_whole_assignment_and_gradient_against_exhaustive_enumeration(self):
        scores = torch.arange(32).reshape(2, 4, 4).sin().requires_grad_()
        expected = []
        for s in scores.double():
            values = torch.stack(
                [sum(s[c, j] for c, j in enumerate(p)) / 4 for p in permutations(range(4))]
            )
            expected.append(-values[0] + 0.7 * 0.2 * torch.logsumexp((values - values[0]) / 0.2, 0))
        reference = torch.stack(expected).mean().float()
        loss = tr.assignment_loss(scores, 0.7, 0.2)
        torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(
            torch.autograd.grad(loss, scores)[0], torch.autograd.grad(reference, scores)[0]
        )

    def test_equal_scores_chance_signal_and_assignment_shift_invariance(self):
        tied = torch.full((1, 4, 4), -2.0, requires_grad=True)
        loss = tr.assignment_loss(tied, 0.5, 0.25)
        self.assertAlmostEqual(float(loss.detach()), 2 + 0.125 * math.log(24), places=6)
        expected = (0.5 / 4 - 1.5 * torch.eye(4)) / 4
        torch.testing.assert_close(torch.autograd.grad(loss, tied)[0][0], expected)

        def penalty(s):
            return tr.assignment_loss(s, 1.0, 0.2) + s.diagonal(dim1=1, dim2=2).mean()

        scores = torch.eye(4).unsqueeze(0) - 3
        shift = torch.tensor([1, 4, 2, -5])
        for other in (scores + shift[:, None], scores - 2 * shift):
            torch.testing.assert_close(penalty(scores), penalty(other))

    def test_tiny_temperature_and_permuted_control(self):
        aligned = torch.eye(4).unsqueeze(0) - 1
        swapped = aligned.roll(1, 1).requires_grad_()
        identity = torch.eye(4).unsqueeze(0)
        expected = (2 * identity.roll(1, 1) - 3 * identity) / 4
        for temp in (1e-8, 1e-40):
            torch.testing.assert_close(tr.assignment_loss(aligned, 2, temp), torch.tensor(0.0))
            torch.testing.assert_close(tr.assignment_loss(swapped, 0, temp), torch.tensor(1.0))
            loss = tr.assignment_loss(swapped, 2, temp)
            torch.testing.assert_close(loss, torch.tensor(3.0))
            torch.testing.assert_close(torch.autograd.grad(loss, swapped)[0], expected)

    def test_reject_invalid_metadata_and_cold_values(self):
        for args in ((0, 2, 3, 1), (1, -1, 2, 1), (1, 1, False, 1), (1, 1, 2, 1.5)):
            with self.assertRaises(ValueError):
                tr.ToneReadout(*args)
        layer = tr.ToneReadout(2, 1, 3, 7)
        for x in (torch.zeros(3), torch.zeros(1, 3), torch.ones(1, 2).double()):
            with self.assertRaises(ValueError):
                layer(x)
        with self.assertRaises(ValueError):
            layer.validate(torch.tensor([[float("nan"), 0]]))
        args = [torch.zeros(5, 4, 3), *reference_rows(torch.float32)[2]]
        for i, bad in (
            (0, args[0].half()),
            (1, args[1].T),
            (2, args[2].half()),
            (3, args[3].to("meta")),
            (4, args[4].int()),
        ):
            with self.assertRaises(ValueError):
                tr.logp(*args[:i], bad, *args[i + 1:])
        for pos in (-2, 3):
            with self.assertRaises(ValueError):
                tr.validate_logp(*args[:-1], torch.full((5,), pos))
        with self.assertRaises(ValueError):
            tr.validate_logp(*args[:2], torch.full((5,), float("nan")), *args[3:])
        for scores in (torch.zeros(1, 4, 4).half(), torch.zeros(4, 4), torch.zeros(0, 4, 4)):
            with self.assertRaises(ValueError):
                tr.assignment_loss(scores, 1, 1)
        for weight, temp in ((-1, 1), (1, 0), (1, float("nan")), (float("inf"), 1)):
            with self.assertRaises(ValueError):
                tr.assignment_loss(torch.zeros(1, 4, 4), weight, temp)
        with self.assertRaises(ValueError):
            tr.validate_scores(torch.full((1, 4, 4), float("-inf")))
