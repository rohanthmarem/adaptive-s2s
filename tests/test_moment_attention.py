import unittest

import numpy as np
import torch

from adaptive_s2s.moment_attention import (
    MomentBank,
    MomentReader,
    TickBatch,
    coefficients,
    moments,
)


def bank():
    r = np.random.default_rng(63)
    return MomentBank(
        r.normal(size=(10, 192)).astype(np.float16), np.array([2, 1, 4, 3]), 92007
    )


def make(arm):
    torch.manual_seed(911)
    return MomentReader(arm, 12, 16, 0.3, 0.15)


class Chronology(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_grouping_duplicate_and_single(self):
        data = bank()
        batch = data.batch(torch.tensor([1, 3, 3]))
        self.assertEqual(batch.row.tolist(), [0, 1, 1, 1, 2, 2, 2])
        self.assertEqual(batch.time.flatten().tolist(), [0, -1, 0, 1, -1, 0, 1])
        self.assertEqual(batch.values.dtype, torch.float32)
        torch.testing.assert_close(batch.values[1:4], batch.values[4:])
        self.assertEqual(
            batch.permuted[1:4].flatten().sort().values.tolist(), [-1, 0, 1]
        )
        torch.testing.assert_close(batch.permuted[1:4], batch.permuted[4:])
        torch.testing.assert_close(
            batch.permuted, bank().batch(torch.tensor([1, 3, 3])).permuted
        )

    def test_partial_and_invalid_bank(self):
        x = np.ones((4, 192), np.float16)
        for counts in [
            np.array([0, 4]),
            np.array([1, 2]),
            np.array([4.0]),
            np.array([5]),
        ]:
            with self.assertRaises(ValueError):
                MomentBank(x, counts, 92007)
        for bad in [
            np.zeros((4, 64), np.float16),
            x.astype(np.float32),
            np.full_like(x, np.inf),
        ]:
            with self.assertRaises(ValueError):
                MomentBank(bad, np.array([2, 2]), 92007)
        for idx in [
            torch.tensor([]),
            torch.tensor([2.0, 3.0]),
            torch.tensor([-1]),
            torch.tensor([4]),
            torch.ones(1, 1, dtype=torch.long),
        ]:
            with self.assertRaises(ValueError):
                bank().batch(idx)

    def test_stable_softmax_even_with_extreme_scores(self):
        logits = torch.tensor(
            [[10000.0, -10000.0] * 2, [0.0, -10000.0] * 2, [-10000.0, 0.0] * 2],
            requires_grad=True,
        )
        row = torch.tensor([0, 0, 1])
        weights = coefficients(logits, row, 2)
        torch.testing.assert_close(
            weights, torch.tensor([[1.0, 0.5] * 2, [0.0, 0.5] * 2, [1.0, 1.0] * 2])
        )
        weights.sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_weighted_centered_variance_for_interleaved_heads(self):
        y = torch.tensor([0.0, 4.0, 16.0])[:, None].expand(3, 192)
        r = torch.tensor([0, 0, 1])
        a = torch.tensor(
            [[0.25, 0.5, 0.75, 0.0], [0.75, 0.5, 0.25, 1.0], [1.0, 1.0, 1.0, 1.0]]
        )
        m, s = moments(y, r, a, 2)
        torch.testing.assert_close(
            m, torch.tensor([[3.0, 2.0, 1.0, 4.0] * 48, [16.0] * 192])
        )
        torch.testing.assert_close(
            s, (torch.tensor([[3.0, 4.0, 3.0, 0.0] * 48, [0.0] * 192]) + 1e-5).sqrt()
        )

    def test_invalid_groups_and_nonfinite_logits_fail(self):
        for q, r, n in [
            (torch.zeros(3, 4), [0, 0, 2], 3),
            (torch.zeros(3, 4), [0, 1, 2], 2),
            (torch.zeros(3, 4), [0, 1], 2),
            (torch.zeros(3, 3), [0, 1, 1], 2),
            (torch.full((3, 4), float("nan")), [0, 0, 1], 2),
        ]:
            with self.assertRaises(ValueError):
                coefficients(q, torch.tensor(r), n)

    def test_time_ablation_and_shuffle_change_only_time(self):
        data = bank().batch(torch.tensor([0, 2, 3]))
        shifted = TickBatch(
            data.values, data.row, -data.time, data.permuted, data.count
        )
        for arm in ["ordered", "content", "uniform", "permuted"]:
            model = make(arm)
            m, s = model.pool(data)
            m2, s2 = model.pool(shifted)
            self.assertEqual(torch.equal(m, m2), arm != "ordered")
            self.assertEqual(torch.equal(s, s2), arm != "ordered")
            if arm == "uniform":
                for i, x in enumerate(data.values.split((2, 4, 3))):
                    torch.testing.assert_close(x.mean(0), m[i])
                    torch.testing.assert_close(
                        (x.var(0, correction=0) + 1e-5).sqrt(), s[i]
                    )
            if arm == "permuted":
                m3, s3 = make("ordered").pool(
                    TickBatch(
                        data.values, data.row, data.permuted, data.time, data.count
                    )
                )
                torch.testing.assert_close(m, m3)
                torch.testing.assert_close(s, s3)
        with self.assertRaises(ValueError):
            make("best")

    def test_no_cross_turn_dependence_with_unequal_lengths(self):
        ids = torch.tensor([2, 0, 1, 3])
        data = bank()
        for arm in ["ordered", "content", "uniform", "permuted"]:
            model = make(arm)
            mean, sd = model.pool(data.batch(ids))
            for i, k in enumerate(ids):
                m, s = model.pool(data.batch(k.reshape(1)))
                torch.testing.assert_close(m[0], mean[i])
                torch.testing.assert_close(s[0], sd[i])

    def test_attention_gets_a_gradient_and_uniform_control_has_no_score_effect(self):
        data = bank().batch(torch.tensor([2, 1, 0, 3]))
        x = torch.randn(4, 960)
        for arm in ["ordered", "content", "uniform", "permuted"]:
            model = make(arm)
            scores, individual = model(x, x * 0, model.pool(data))
            self.assertEqual(scores.shape, (4, 8))
            self.assertEqual(individual.shape, (4, 6, 8))
            (individual.square().sum() + scores.square().sum()).backward()
            g = model.attention[0].weight.grad
            if arm == "uniform":
                self.assertTrue(g is None or not g.any())
            else:
                self.assertTrue(torch.isfinite(g).all() and g[:, :192].abs().sum() > 0)
                self.assertEqual(bool(g[:, 192:].abs().sum() > 0), arm != "content")

    def test_cached_moments_respect_current_row_order_and_ignore_other_histories(self):
        model = make("ordered").eval()
        data = bank()
        ids = torch.tensor([3, 1, 0])
        x = torch.randn(3, 960)
        cached = model.bind(data, ids, x, 2)
        self.assertFalse(cached.training)
        with torch.inference_mode():
            for h in (torch.zeros_like(x), torch.randn_like(x)):
                observed = cached(x, h)
                actual = model(x, h, model.pool(data.batch(ids)))
                for a, b in zip(observed, actual, strict=True):
                    torch.testing.assert_close(a, b)
            with self.assertRaises(ValueError):
                cached(x.flip(0), x)
            with self.assertRaises(ValueError):
                model.train().bind(data, ids, x, 2)
