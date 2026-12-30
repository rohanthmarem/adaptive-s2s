import unittest
from itertools import combinations

import numpy as np
import torch

from scripts import v6_grounded_step as step
from scripts import v6_grounded_step_data as data
from scripts import v6_grounded_step_fit as fit


def legal(width):
    yield ()
    for n in range(1, width + 1):
        for path in combinations(range(width), n):
            jumps = [b - a for a, b in zip(path, path[1:]) if b != a + 1]
            if len(jumps) <= 1:
                yield path


def potential(x, bias, path):
    if not path:
        return bias[0]
    deleted = [i for i in range(path[0], path[-1] + 1) if i not in path]
    value = x[path[0], 0] + x[path[-1], 1] + x[list(path), 2].sum()
    if deleted:
        return value + bias[2] + x[deleted[0], 3] + x[deleted[-1], 4] + x[deleted, 5].sum()
    return value + bias[1]


def exhaustive(tokens, modes, n, target):
    paths = list(legal(n))
    energies = torch.stack([potential(tokens, modes, p) for p in paths])
    chosen = energies[paths.index(target)]
    wrong = torch.stack([x for p, x in zip(paths, energies, strict=True) if p != target]).amax()
    return (
        torch.logsumexp(energies, 0) - chosen,
        torch.relu(1 + wrong - chosen), energies[1:].amax() - energies[0],
    )


class LatticeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fit.cpu()

    def test_joint_normalization_hardest_rival_and_gradients_against_exhaustive_paths(self):
        generator = torch.Generator().manual_seed(84)
        lengths = [1, 3, 5, 6, 7, 7]
        paths = [(), (2,), (0, 1, 2), (1, 3, 4), (0, 1, 5, 6), ()]
        tok = torch.randn((6, 7, 6), generator=generator, dtype=torch.float64, requires_grad=True)
        bias = torch.randn((6, 3), generator=generator, dtype=torch.float64, requires_grad=True)
        valid = torch.arange(7) < torch.tensor(lengths)[:, None]
        nll, hinge, delta = fit.path_loss(tok, bias, valid, paths)
        truth = torch.stack([
            torch.stack(exhaustive(tok[i], bias[i], n, paths[i])) for i, n in enumerate(lengths)
        ])
        observed = torch.stack((nll, hinge, delta), dim=1)
        torch.testing.assert_close(observed, truth, rtol=1e-11, atol=1e-11)
        dx, db = torch.autograd.grad(observed.sum(), (tok, bias))
        expected_dx, expected_db = torch.autograd.grad(truth.sum(), (tok, bias))
        torch.testing.assert_close(dx, expected_dx, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(db, expected_db, rtol=1e-10, atol=1e-10)
        self.assertTrue((dx[~valid] == 0).all())

    def test_hardest_wrong_can_keep_the_gold_gap_but_change_one_flank(self):
        x = torch.zeros((1, 5, 6))
        x[0, :, 2] = torch.tensor([0.25, 3.0, -9.0, 3.0, 0.5])
        x[0, 2, 3:] = 4
        gold = (0, 1, 3, 4)
        _, hinge, _ = fit.path_loss(x, torch.zeros((1, 3)), torch.ones((1, 5), dtype=torch.bool), [gold])
        self.assertAlmostEqual(hinge.item(), 0.75)
        layout = step.view(step.Input("a b c d e"))
        chosen, _ = fit.decisions(layout, fit.Scores(x, torch.zeros(1, 3), torch.zeros(1, 2), torch.zeros(1, 1, 2)))
        self.assertEqual(chosen.path, gold)

    def test_mode_tie_abstains_and_forced_choice_can_select(self):
        layout = step.view(step.Input("Here. Then."))
        scores = fit.Scores(torch.zeros(1, 4, 6), torch.zeros(1, 3), torch.zeros(1, 3), torch.ones(1, 2, 2))
        main, forced = fit.decisions(layout, scores)
        self.assertEqual((main.path, main.index, main.auxiliary), ((), -1, (0.0, 0.0)))
        self.assertEqual((forced.path, forced.index, forced.auxiliary), ((0,), 0, (1.0, 1.0)))
        scores.sentences[:, 1:] = 1
        self.assertEqual(fit.decisions(layout, scores)[0].index, -1)
        scores.sentences[:, 2] = 2
        self.assertEqual(fit.decisions(layout, scores)[0].index, 1)

    def test_scope_null_and_switch_objective(self):
        logits = torch.tensor([[3.0, 0.0, 2.5], [1.0, 3.0, 2.0]])
        nll, margin, delta = fit.policy_loss(logits, [-1, 1])
        torch.testing.assert_close(nll, torch.logsumexp(logits, 1) - torch.tensor([3.0, 2.0]))
        torch.testing.assert_close(margin, torch.tensor([0.5, 2.0]))
        torch.testing.assert_close(delta, torch.tensor([-0.5, 2.0]))
        values = torch.tensor([2, -2, 2, 2, 2, 2, -2, -2, -2, -2], dtype=torch.float32)
        choices = torch.tensor([[0.0, 3.0, 0.0], [0.0, 0.0, 3.0], [3.0, 0.0, 0.0], [3.0, 0.0, 0.0]] * 2)
        labels = [data.Label((), j, None) for j in (None, None, 0, 1, -1, -1, 0, 1, -1, -1)]
        self.assertEqual(fit.change_loss(values, choices, labels).item(), 0.0)
        self.assertGreater(fit.change_loss(-values, choices, labels).item(), 0.0)
        self.assertGreater(fit.change_loss(values, choices[:, (0, 2, 1)], labels).item(), 0.0)


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fit.cpu()

    def test_batching_has_whole_units_and_matched_budgets(self):
        added = data.added()
        older = tuple(data.Example("P63", x.item, x.label) for x in added[:43])
        rows = (*older, *added[:90])
        rng = np.random.Generator(np.random.PCG64(84))
        for augmented in (True, False):
            seen = []
            for indices in fit.batches(rows, rng, augmented=augmented):
                self.assertTrue(1 <= len(indices) <= 40)
                self.assertEqual(len({rows[i].source for i in indices}), 1)
                if rows[indices[0]].source == "added":
                    for i in range(0, len(indices), 10):
                        block = indices[i:i + 10]
                        self.assertEqual((block[0] - len(older)) % 10, 0)
                        self.assertEqual(block, list(range(block[0], block[0] + 10)))
                seen.extend(indices)
            self.assertEqual(sorted(seen), list(range(len(rows) if augmented else len(older))))

    def test_single_joint_backward_and_numeric_weight_reload(self):
        examples = tuple(data.block(6, 2, 1))
        layouts = [step.view(x.item) for x in examples]
        rng = np.random.Generator(np.random.PCG64(84017))
        matrices = [rng.standard_normal((len(v.words), step.FEATURES)).astype(np.float16) for v in layouts]
        batch = fit.tensors(layouts, matrices)
        heads = {k: fit.Reader() for k in step.HEADS}
        model = heads["shared"]
        scores = model(*batch)
        loss = fit.objective(scores, batch[2], [row.label for row in examples], True)
        loss.backward()
        for param in model.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())
        tensor = fit.arrays(heads)
        restored = fit.restore(tensor)
        layout, matrix = layouts[2], matrices[2]
        first = fit.infer(model, layout, matrix)
        self.assertEqual(fit.infer(restored["shared"], layout, matrix), first)
        self.assertEqual(
            step.resolve(model, examples[2].item.history, examples[2].item.request, encoder=lambda _: matrix), first[0],
        )
        singleton = model(*fit.tensors([layout], [matrix]))
        torch.testing.assert_close(singleton.modes[0], scores.modes[2], rtol=1e-4, atol=1e-5)
        key = next(iter(tensor))
        for bad in (tensor | {"extra": np.ones(1)}, tensor | {key: tensor[key].astype(np.float64)}):
            with self.assertRaises(ValueError):
                fit.restore(bad)
        tensor[key].flat[0] = np.nan
        with self.assertRaises(ValueError):
            fit.restore(tensor)
