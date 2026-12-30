import json
import unittest

import numpy as np
import torch
from test_v6_reversal_fit import TinyLM, dense

from inkling_duplex.reversal import Reversal
from scripts import v6_free_reply_fit as training


def sample():
    prompts = np.array([[3, 5, 4, -1, -1], [1, 5, 7, 4, -1]], np.int64)
    targets = np.array(
        [[[6, 2, -1, -1], [8, 30, 2, -1]], [[9, 8, 10, 2], [11, 2, -1, -1]]], np.int64
    )
    return prompts, targets


class ReplyFitTests(unittest.TestCase):
    def test_every_label_and_gradient_matches_independent_unpadded_teacher(self):
        lm = TinyLM()
        prompts, answers = sample()
        adapter = Reversal(lm, seed=42)
        bound = adapter.bind(lm)
        params = tuple(adapter.parameters())
        real = training.loss(bound, prompts, answers, stops=(2, 0))
        expected = -torch.stack(
            [
                dense(bound, torch.from_numpy(p[p >= 0]), torch.from_numpy(r)).mean()
                for p, pair in zip(prompts, answers, strict=True)
                for r in pair
            ]
        ).mean()
        torch.testing.assert_close(real, expected)
        for g, h in zip(
            torch.autograd.grad(real, params),
            torch.autograd.grad(expected, params),
            strict=True,
        ):
            torch.testing.assert_close(g, h, atol=1e-6, rtol=1e-5)

    def test_bad_teacher_or_gap_rejected(self):
        lm = TinyLM()
        for wrong in (
            [2, -1, -1, -1],
            [3, 2, 2, -1],
            [0, 2, -1, -1],
            [4, -1, 2, -1],
            [1, 32, 2, -1],
            [1, 3, -1, -1],
        ):
            p, t = sample()
            t[1, 0] = wrong
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                training.loss(lm, p, t, stops=(2, 0))
        p, t = sample()
        p[0, 1] = -1
        with self.assertRaises(ValueError):
            training.loss(lm, p, t, stops=(2, 0))

    def test_one_prediction_per_row_and_no_gold_fallback(self):
        row = np.array([[100, -100, 0, 0], [-1, 1, 2, -1], [-3, 3, 0, 1]], np.float32)
        choice = training.route(row)
        self.assertEqual(choice.tolist(), [True, False, True, False])
        for bad in (row[1:], row.T, row.astype(np.float16), np.full_like(row, np.nan)):
            with self.assertRaises(ValueError):
                training.route(bad)

    def test_equal_bound_hints_preserve_final_weights_and_seed_order(self):
        lm = TinyLM()
        before = {k: v.clone() for k, v in lm.state_dict().items()}
        p, t = sample()
        p = np.tile(p, (4, 1))
        t = np.tile(t, (4, 1, 1))
        branches = training.train(lm, p, p.copy(), t, stops=(2, 0))
        states, records = branches
        self.assertEqual(records["plain"], records["hinted"])
        self.assertNotEqual(records["plain"]["initial"], records["plain"]["final"])
        self.assertEqual(records["plain"]["updates"], 2)
        self.assertEqual(records["plain"]["tokens"], int((t >= 0).sum()) * 2)
        json.dumps(records, allow_nan=False)
        for k, v in states["hinted"].items():
            self.assertTrue(torch.equal(states["plain"][k], v))
            self.assertNotEqual(states["plain"][k].data_ptr(), v.data_ptr())
        self.assertTrue(
            all(torch.equal(v, before[k]) for k, v in lm.state_dict().items())
        )

    def test_hints_and_order_are_counterfactual_only(self):
        lm = TinyLM()
        p, t = sample()
        p = np.tile(p, (4, 1))
        t = np.tile(t, (4, 1, 1))
        states, stats = training.train(lm, p, p[::-1].copy(), t, stops=(2, 0))
        a, b = stats["plain"], stats["hinted"]
        for key in ("initial", "order", "tokens", "updates"):
            self.assertEqual(a[key], b[key])
        self.assertNotEqual(a["final"], b["final"])
        states["plain"][next(iter(states["plain"]))].zero_()
        with self.assertRaises(ValueError):
            training.restore(lm, states["plain"], a)
        with self.assertRaises(ValueError):
            training.train(lm, p[:7], p[:7], t[:7], stops=(2, 0))
