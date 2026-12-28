import unittest

import torch
from torch.nn import functional as F

from scripts import v6_assignment_loss as objective


class AssignmentTests(unittest.TestCase):
    def setUp(self):
        self.pad = 0
        self.stop = 9
        self.labels = torch.tensor(
            [[4, 2, 9, 0], [4, 3, 9, 0], [4, 2, 9, 0], [6, 1, 2, 9], [6, 9, 0, 0]]
        )
        self.groups = torch.tensor([19, 19, 19, 21, 21])
        self.edges = objective.pairs(self.labels, self.groups, self.pad, self.stop)

    def test_first_difference_once_including_shorter_answer_stop(self):
        self.assertEqual(self.edges.tolist(), [[0, 1, 1], [1, 2, 1], [3, 4, 1]])

    def test_packing_never_splits_a_phrase_and_replays(self):
        groups = torch.tensor(
            [13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1] * 2 + [3, 10, 8, 5, 3, 10, 8, 5]
        )

        def order(seed):
            return [
                [part.tolist() for part in pack] for pack in objective.batches(groups, seed, 8, 8)
            ]

        selected = order(710)
        self.assertEqual(selected, order(710))
        self.assertNotEqual(selected, order(711))
        seen = []
        rows = []
        for pack in selected:
            before = len(seen)
            for part in pack:
                self.assertLessEqual(len(part), 8)
                unique = groups[part].unique().tolist()
                seen.extend(unique)
                rows.extend(part)
            self.assertIn(len(seen) - before, (5, 8))
        self.assertEqual(sorted(seen), groups.unique().tolist())
        self.assertEqual(sorted(rows), list(range(len(groups))))

    def test_oversized_group_and_singleton_refused(self):
        for groups in (torch.tensor([1, 1, 2]), torch.ones(5, dtype=torch.long)):
            with self.assertRaises(ValueError):
                list(objective.batches(groups, 453, 8, 8))

    def test_equal_logits_and_nonzero_opposing_signal(self):
        logits = torch.zeros(5, 4, 10, requires_grad=True)
        losses, active = objective.ranking(logits, self.labels, self.edges)
        self.assertTrue(active.all())
        torch.testing.assert_close(losses, torch.full((5,), 0.69314718))
        losses.mean().backward()
        self.assertLess(logits.grad[0, 1, 2], 0)
        self.assertGreater(logits.grad[1, 1, 2], 0)
        self.assertLess(logits.grad[4, 1, 9], 0)
        self.assertEqual(torch.count_nonzero(logits.grad[:, [0, 2, 3]]).item(), 0)

    def test_group_specific_common_language_bias_cancels(self):
        logits = torch.randn(
            5, 4, 10, generator=torch.Generator().manual_seed(557), dtype=torch.float64
        )
        first, _ = objective.ranking(logits, self.labels, self.edges)
        bias = torch.arange(10, dtype=torch.float64).view(1, 1, -1)
        second, _ = objective.ranking(logits + bias, self.labels, self.edges)
        torch.testing.assert_close(first, second, rtol=0, atol=1.0e-10)

        def direct(i, j):
            x, y = self.labels[[i, j], 1]
            margin = (logits[i, 1, x] - logits[i, 1, y] + logits[j, 1, y] - logits[j, 1, x]) / 2
            return F.softplus(-margin)

        a, b, c = direct(0, 1), direct(1, 2), direct(3, 4)
        torch.testing.assert_close(first, torch.stack([a, (a + b) / 2, b, c, c]))

    def test_no_alternative_falls_back_to_standard_loss(self):
        labels = self.labels[[0, 2]]
        edges = objective.pairs(labels, self.groups[[0, 2]], 0, 9)
        self.assertEqual(tuple(edges.shape), (0, 3))
        vec = torch.tensor([0.18, 0.63])
        losses, mask = objective.ranking(torch.zeros(2, 4, 10), labels, edges)
        self.assertFalse(mask.any())
        torch.testing.assert_close(objective.mix(vec, losses, mask, 0.25), vec)
        with self.assertRaises(ValueError):
            objective.mix(vec, losses, mask, 1.5)

    def test_wrong_answer_both_directions_is_worse(self):
        logits = F.one_hot(self.labels, 10).float()
        good, _ = objective.ranking(logits, self.labels, self.edges)
        bad, _ = objective.ranking(-logits, self.labels, self.edges)
        self.assertTrue((good < bad).all())
        torch.testing.assert_close(bad - good, torch.ones(len(logits)))

    def test_microbatch_matches_gold_path_and_gradients(self):
        from test_v6_contrast import language_model, settings

        from scripts import v6_contrast_loss as prior
        from scripts import v6_prosem_qwen_gpu as qa

        torch.set_num_threads(1)
        lm = language_model()
        config = settings()
        cfg = config["training"] | config["frozen"]
        prompts = torch.tensor([[14, 15, 15, 16, 11, 12]] * 3 + [[14, 15, 15, 16, 21, 0]] * 2)
        values = torch.randn(5, 2, 8)
        bridge = qa.initialize(lm, cfg, values, None)
        weight = prior.weights(self.labels, prior.decisions(self.labels, self.groups, 0, 9), 0, 0.5)
        params = tuple(bridge.parameters())
        original = prior.vector(lm, prompts, self.labels, 0, bridge, values, weight, 3)
        change = objective.vector(
            lm, prompts, self.labels, 0, bridge, values, weight, 3, self.edges, 0
        )
        torch.testing.assert_close(original, change)
        a = torch.autograd.grad(original.sum(), params)
        b = torch.autograd.grad(change.sum(), params)
        for x, y in zip(a, b, strict=True):
            torch.testing.assert_close(x, y)
        paired = objective.vector(
            lm, prompts, self.labels, 0, bridge, values, weight, 3, self.edges, 0.25
        )
        c = torch.autograd.grad(paired.sum(), params)
        self.assertTrue(any(not torch.allclose(aa, cc) for aa, cc in zip(a, c, strict=True)))
        self.assertTrue(all(torch.isfinite(cc).all() for cc in c))
        self.assertTrue(all(v.grad is None for v in lm.parameters()))

    def test_truncated_or_missing_stop_is_invalid(self):
        wrong = self.labels.clone()
        wrong[0, 1] = 9
        with self.assertRaises(ValueError):
            objective.pairs(wrong, self.groups, 0, 9)
