from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from adaptive_s2s import deep_consensus as subject


class Voting(unittest.TestCase):
    def setUp(self):
        self.labels = torch.zeros((5, 8))
        self.labels[:, 0] = torch.tensor([1, 1, 0.25, 0, 1])
        self.labels[:, 1] = 1 - self.labels[:, 0]
        self.speakers = torch.tensor([0, 0, 1, 2, 3])
        self.codes = torch.tensor([6, 6, 6, 6, 8])
        self.vectors = torch.eye(5, requires_grad=True)

    def loss(self, x=None):
        return subject.agreement(
            self.vectors if x is None else x,
            self.labels,
            self.codes,
            self.speakers,
            0.12,
        )

    def test_eligible_different_speaker_same_corpus_includes_zero_affinity_as_negative(
        self,
    ):
        torch.testing.assert_close(
            self.loss(),
            torch.tensor([math.log(2), math.log(2), math.log(3), math.log(3), 0.0]),
        )
        x = self.vectors.detach().clone()
        x[2] = x[0]
        self.assertAlmostEqual(
            float(self.loss(x)[0]), math.log1p(math.exp(-1 / 0.12)), places=6
        )
        x[4] = x[0]
        x[1] = x[0]
        self.assertAlmostEqual(
            float(self.loss(x)[0]), math.log1p(math.exp(-1 / 0.12)), places=6
        )

    def test_soft_vote_dot_product_sets_conditional_not_binary_pair_weights(self):
        x = self.vectors.detach().clone()
        x[2] = x[0]
        logits = torch.tensor([1 / 0.12, 0.0, 0.0])
        target = torch.tensor([0.2, 0.2, 0.6])
        self.assertAlmostEqual(
            float(self.loss(x)[2]),
            float(-(target * logits.log_softmax(-1)).sum()),
            places=5,
        )
        torch.testing.assert_close(self.loss(x * 4), self.loss(x))

    def test_disjoint_anchor_and_singleton_do_not_gain_pseudo_targets(self):
        self.labels[2] = self.labels[3]
        self.speakers[3] = self.speakers[2]
        loss = self.loss()
        self.assertTrue(torch.equal(loss, torch.zeros(5)))
        loss.sum().backward()
        self.assertTrue(torch.equal(self.vectors.grad, torch.zeros_like(self.vectors)))

    def test_gradient_is_finite_for_identical_or_zero_embeddings(self):
        for n in [0.0, 1.0]:
            x = torch.full((5, 12), n, requires_grad=True)
            self.loss(x).sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_rows_permute_together(self):
        indices = torch.tensor([4, 2, 3, 1, 0])
        self.assertTrue(
            torch.allclose(
                subject.agreement(
                    *(
                        t[indices]
                        for t in [self.vectors, self.labels, self.codes, self.speakers]
                    ),
                    0.12,
                ),
                self.loss()[indices],
            )
        )

    def test_malformed_values_rejected(self):
        for bad in [-1.0, float("inf"), float("nan")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                subject.agreement(
                    self.vectors, self.labels, self.codes, self.speakers, bad
                )
        for bad in [
            self.labels[:, :7],
            self.labels * 1.02,
            self.labels[:-1],
            self.labels * float("nan"),
        ]:
            with self.assertRaises(ValueError):
                subject.agreement(self.vectors, bad, self.codes, self.speakers, 0.12)
        for bad in [self.speakers.float(), self.speakers[:3], self.speakers[:, None]]:
            with self.assertRaises(ValueError):
                subject.agreement(self.vectors, self.labels, self.codes, bad, 0.12)

    def test_shuffle_only_within_voice_and_source_uses_independent_rng(self):
        codes = np.repeat([6, 7, 8], 12)
        speakers = np.tile(np.repeat(["alice", "bob"], 6), 3)
        index = subject.groups(codes, speakers)
        first = subject.permutation(index, np.random.default_rng(41))
        self.assertEqual(first.dtype, np.int64)
        np.testing.assert_array_equal(codes[first], codes)
        np.testing.assert_array_equal(speakers[first], speakers)
        np.testing.assert_array_equal(
            first, subject.permutation(index, np.random.default_rng(41))
        )
        self.assertGreater((first != np.arange(len(first))).sum(), 14)
        np.testing.assert_array_equal(np.sort(first), np.arange(len(codes)))
        with self.assertRaises(ValueError):
            subject.groups(codes, speakers[1:])
        with self.assertRaises(ValueError):
            subject.permutation(np.array([0, 2, 3]), np.random.default_rng(41))


class Listener(unittest.TestCase):
    def test_fusion_capture_exact_output_and_gradient_without_parameter_change(self):
        torch.manual_seed(18)
        model = subject.SevenViews(3, 8, 9, 0.3, 0.15)
        x = torch.randn(11, 21)
        other = torch.randn_like(x)
        keys = list(model.state_dict())
        torch.manual_seed(25)
        standard, heads = model(x, other)
        torch.manual_seed(25)
        combined, individual, h = model.training_output(x, other)
        self.assertTrue(torch.equal(standard, combined))
        self.assertTrue(torch.equal(heads, individual))
        self.assertEqual(h.shape, (11, 9))
        self.assertEqual(individual.shape, (11, 7, 8))
        h.sum().backward()
        self.assertTrue(all(net[0].weight.grad is not None for net in model.paths))
        self.assertIsNone(model.fusion[-1].weight.grad)
        self.assertEqual(keys, list(model.state_dict()))
        self.assertFalse(model.fusion[0][2]._forward_hooks)
        self.assertEqual(model.fusion[0][0].in_features, 7 * 8)
        with self.assertRaises(ValueError):
            model.training_output(x, other[:2])
        self.assertFalse(model.fusion[0][2]._forward_hooks)

    def test_contrast_training_signal_reaches_encoder_heads(self):
        torch.manual_seed(9)
        model = subject.SevenViews(4, 10, 12, 0, 0)
        x = torch.randn(6, 28)
        targets = torch.eye(8)[:3].repeat(2, 1)
        _, _, hidden = model.training_output(x, x * 0.3)
        subject.agreement(
            hidden, targets, torch.full((6,), 6), torch.arange(6), 0.12
        ).sum().backward()
        self.assertTrue(all(net[0].weight.grad.abs().sum() > 0 for net in model.paths))
        self.assertTrue(all(p.grad is None for p in model.heads.parameters()))
