import os
import unittest

from scripts import policy_spokenwoz as p87

os.environ.update(p87.ENV)

import numpy as np
import torch

from scripts import policy_spokenwoz_data as data
from scripts import policy_spokenwoz_link_audit as audit
from scripts import policy_spokenwoz_link_model as model


def inputs():
    first = ("Which area?", "In the west")
    second = ("How many?", "For three please")
    memory = ((None, "A table"), first, second)
    rows = (
        audit.Cell(memory[:1], first[0]), audit.Cell(memory[:2], first[0]),
        audit.Cell(memory[:2], second[0]), audit.Cell(memory, first[0]),
        audit.Cell(memory, second[0]),
    )
    rng = np.random.default_rng(91)
    vectors = {
        text: rng.normal(size=(len(data.words(text)), 384)).astype("<f2")
        for text in sorted(set().union(*(cell.texts() for cell in rows)))
    }
    return rows, vectors, [(0, 0, 0), (2, 2, 1), (0, 0, 0), (2, 2, 1), (3, 1, 1)]


class ReaderTests(unittest.TestCase):
    def test_padded_spans_and_prefix_sums_match_explicit_enumeration(self):
        parts = torch.arange(1, 25, dtype=torch.float32).reshape(1, 2, 4, 3)
        widths = torch.tensor([[4, 2]])
        bias = torch.arange(12, dtype=torch.float32)
        scores = model.spans(parts, widths, bias)
        self.assertEqual(scores.shape, (1, 2, 48))
        for j, size in enumerate((4, 2)):
            for start in range(4):
                for length in range(1, 13):
                    value = scores[0, j, start * 12 + length - 1].item()
                    if start + length > size:
                        self.assertLess(value, -1000)
                    else:
                        block = parts[0, j, start:start + length]
                        expected = block[0, 0] + block[-1, 1] + block[:, 2].mean() + bias[length - 1]
                        self.assertAlmostEqual(value, expected.item(), places=5)

    def test_link_competes_with_null_and_ties_never_resolve_by_turn_order(self):
        spans = np.zeros((3, 36))
        spans[1, 13] = 5
        widths = [2, 3, 3]
        self.assertEqual(model.decode([0, 2, -1], spans, widths), (3, 4))
        self.assertEqual(model.decode([0, 0, -1], spans, widths), ())
        self.assertEqual(model.decode([2, 2, -1], spans, widths), ())
        self.assertEqual(model.decode([3, 2, -1], spans, widths, only=1), (3, 4))
        spans[1, 12] = 5
        self.assertEqual(model.decode([0, 2, -1], spans, widths), ())
        spans[1, 12] = np.inf
        with self.assertRaises(ValueError):
            model.decode([0, 2, -1], spans, widths)

    def test_permuting_the_links_only_permutes_logits_and_no_keys_cannot_leak(self):
        cells, vectors, _ = inputs()
        net, _ = model.initialize()
        original = cells[-1]
        u0, first, second = original.memory
        swapped = audit.Cell((u0, second, first), original.query)
        with torch.no_grad():
            link, scores = net(*model.batch([original, swapped], vectors))
            torch.testing.assert_close(link[0], link[1, [0, 2, 1]])
            torch.testing.assert_close(scores[0], scores[1, [0, 2, 1]])
            no_keys = [(None, None, None)]
            a = net(*model.batch([original], vectors, no_keys))
            changed = {**vectors, "Which area?": np.zeros_like(vectors["Which area?"])}
            b = net(*model.batch([original], changed, no_keys))
            for x, y in zip(a, b, strict=True):
                torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_same_call_swaps_training_derangement_and_matching_controls(self):
        cells, _, _ = inputs()
        self.assertEqual(model.wrong(cells[0]), (None,))
        self.assertEqual(model.wrong(cells[1]), ("Which area?", None))
        self.assertEqual(model.wrong(cells[3]), (None, "How many?", "Which area?"))
        self.assertEqual([model.exact(c) for c in cells], [None, 1, None, 1, 2])
        repeated = audit.Cell(((None, "Book"), ("Why?", "A"), ("Why?", "B")), "Why?")
        self.assertIsNone(model.exact(repeated))
        distinct = [audit.Cell(((None, "A"), (word, "B")), "Q") for word in ("who", "what", "when", "where")]
        changed = model.shuffled_keys(distinct)
        self.assertEqual(changed, model.shuffled_keys(distinct))
        self.assertCountEqual([pair[1] for pair in changed], ["who", "what", "when", "where"])
        for cell, (blank, key) in zip(distinct, changed, strict=True):
            self.assertIsNone(blank)
            self.assertNotEqual(key, cell.memory[1][0])

    def test_all_null_batch_and_exact_optimizer_continuation(self):
        cells, vectors, targets = inputs()
        network, optimizer = model.initialize()
        self.assertTrue(np.isfinite(model.update(network, optimizer, cells[:1], vectors, targets[:1])))
        saved = model.checkpoint(network, optimizer, 1)
        left = model.update(network, optimizer, cells, vectors, targets)
        restored, continuation = model.restore(saved, 1)
        right = model.update(restored, continuation, cells, vectors, targets)
        self.assertEqual(left, right)
        self.assertEqual(model.checkpoint(network, optimizer, 2), model.checkpoint(restored, continuation, 2))
        with self.assertRaises(ValueError):
            model.restore(saved[:-4], 1)
        with self.assertRaises(ValueError):
            model.update(network, optimizer, cells[:1], vectors, [(1, 1, 2)])
        with self.assertRaises(ValueError):
            model.update(network, optimizer, cells[:1], vectors, [(2, 0, 1)])

    def test_forecast_without_labels_uses_only_legal_local_spans_and_replays(self):
        cells, vectors, _ = inputs()
        models = {arm: model.initialize()[0] for arm in model.ARMS}
        first = model.forecast(models, cells, vectors, 0.4)
        self.assertEqual(first, model.forecast(models, cells, vectors, 0.4))
        for c, record in zip(cells, first, strict=True):
            self.assertEqual(set(record["paths"]), set(model.POLICIES))
            self.assertEqual(len(record["trace"]), 64)
            for path in record["paths"].values():
                if path:
                    self.assertEqual(list(range(path[0], path[-1] + 1)), path)
                    self.assertLessEqual(len(path), 12)
                    self.assertLess(path[-1], len(data.words(c.prompt.history)))
        self.assertFalse(first[0]["paths"]["exact_link"])
        self.assertFalse(first[2]["paths"]["exact_link"])
