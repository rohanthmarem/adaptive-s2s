import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from scripts import v6_grounded_extract as ex


class Shift(nn.Module):
    def forward(self, x):
        return x + 1


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(Shift() for _ in range(24))
        self.calls = []
        self.skip = False

    def forward(self, *, inputs_embeds, use_cache):
        if use_cache:
            raise AssertionError("Unexpected cache")
        self.calls.append(tuple(inputs_embeds.shape[:2]))
        x = inputs_embeds
        for i, layer in enumerate(self.layers):
            if self.skip and i == 19:
                continue
            x = layer(x)
        return SimpleNamespace(last_hidden_state=x)


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Body()
        self.embed = nn.Embedding.from_pretrained(
            torch.arange(80).half()[:, None].expand(80, 1024).clone()
        )
        self.eval()

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.embed


def rows():
    lens = np.array([8, 5, 5, 6])
    ids = np.where(np.arange(9) < lens[:, None], np.arange(36).reshape(4, 9), -1)
    return {
        "ids": ids,
        "prior": ids % 9 == 1,
        "current": ids % 9 == 3,
        "cue": np.array([0, 2, 1, 0]),
    }


class Extract(unittest.TestCase):
    def test_order_tap_baseline_and_unpadded_calls(self):
        lm = LM()
        table = rows()
        features, scores = ex.collect(lm, table, [0, 1])
        self.assertEqual(lm.model.calls, [(2, 5), (2, 5), (1, 6), (1, 8)])
        self.assertEqual(scores.shape, (1, 4))
        np.testing.assert_array_equal(scores, [[31744, 37888, 47104, 57344]])
        self.assertEqual(features["hidden"].shape, (4, 9, 1024))
        self.assertEqual(features["lengths"].tolist(), [8, 5, 5, 6])
        np.testing.assert_array_equal(
            features["hidden"][:, :, 0], np.where(table["ids"] >= 0, table["ids"] + 20, 0)
        )
        for key in ("prior", "current", "cue"):
            np.testing.assert_array_equal(features[key], table[key])
        self.assertFalse(features["hidden"].requires_grad)
        self.assertEqual(len(lm.model.layers[19]._forward_hooks), 0)

    def test_reversed_action_order_and_disabled_tap(self):
        lm = LM()
        lm.model.skip = True
        features, scores = ex.collect(lm, rows(), [1, 0], hidden=False)
        self.assertIsNone(features)
        self.assertTrue((scores < 0).all())
        with self.assertRaises(ValueError):
            ex.collect(lm, rows(), [0, 1])
        self.assertEqual(len(lm.model.layers[19]._forward_hooks), 0)

    def test_replay_failure_releases_hook(self):
        lm = LM()
        h = lm.model.layers[19].register_forward_hook(lambda m, a, b: b + len(lm.model.calls))
        try:
            with self.assertRaises(ValueError):
                ex.collect(lm, rows(), [0, 1])
            self.assertEqual(len(lm.model.layers[19]._forward_hooks), 1)
        finally:
            h.remove()

    def test_labels_never_enter_evaluation(self):
        lm = LM()
        for key in ("fact", "target", "shuffled", "group"):
            with self.assertRaises(ValueError):
                ex.collect(lm, rows() | {key: np.ones(4)}, [0, 1])
        self.assertEqual(lm.model.calls, [])

    def test_reject_invalid_tables_before_forward(self):
        lm = LM()
        for key, i, x in (
            ("prior", (0, 3), True),
            ("current", (1, 6), True),
            ("cue", 0, 3),
            ("ids", (0, 1), -1),
            ("ids", (2, 2), 80),
            ("ids", (1, -1), -2),
            ("prior", (1, 1), False),
        ):
            table = rows()
            table[key][i] = x
            with self.assertRaises(ValueError):
                ex.collect(lm, table, [0, 1])
        self.assertEqual(lm.model.calls, [])

    def test_training_schema(self):
        sample = rows()
        bits = np.array([True, True, False, False])
        X, y, other = ex.separate(sample | {"target": bits, "shuffled": ~bits}, 4)
        self.assertEqual(set(X), set(sample))
        np.testing.assert_array_equal(y, bits)
        np.testing.assert_array_equal(other, ~bits)
        for target in (bits[:3], bits.astype(float), np.ones(4, bool)):
            with self.assertRaises(ValueError):
                ex.separate(sample | {"target": target, "shuffled": bits}, 4)
