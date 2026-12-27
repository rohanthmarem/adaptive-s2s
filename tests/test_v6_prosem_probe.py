import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts import v6_prosem_probe as probe
from scripts.v6_prosem_metrics import Panel


class ProsemProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.labels = np.tile([[0, 1, 2, 3], [4, 5, 6, 0]], (4, 1)).reshape(-1)
        cls.keys = np.array([str(i) for i in range(len(cls.labels))])
        cls.x = np.repeat(np.eye(7, dtype="f")[cls.labels, None], 8, axis=1)
        cls.panel = Panel(
            cls.labels, np.arange(32) // 4, np.arange(32) // 8, np.full(32, 4)
        )

    def test_validation_cannot_set_center_or_scale(self):
        model = probe.Head(self.x).eval()
        before = model.center.clone()
        with torch.inference_mode():
            a = model(torch.from_numpy(self.x[:1]))
            batch = np.r_[self.x[:1], 200 * self.x]
            b = model(torch.from_numpy(batch))[:1]
        torch.testing.assert_close(model.center, before)
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)

    def test_earliest_tie_and_lexical_order_tiebreak(self):
        a = np.ones((32, 7), "f")
        b = 2 * a
        b[:, 0] *= 2
        b += np.eye(7, dtype="f")[self.labels]
        self.assertGreater(probe.quality(self.panel, b, 3), probe.quality(self.panel, a, 1))
        self.assertGreater(probe.quality(self.panel, a, 1), probe.quality(self.panel, a, 2))

    def test_reloaded_heads_reproduce_ensemble(self):
        settings = {**probe.CFG, "seeds": [31, 53], "epochs": 2, "batch": 8}
        record, states, logits = probe.fit(self.x, self.labels, self.x, self.panel, settings)
        self.assertEqual(len(record["curve"]), 2)
        self.assertIn(record["epoch"], [1, 2])
        self.assertGreater(float((logits.argmax(1) == self.labels).mean()), 0.5)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            sha = probe.audio.publish(path, states)
            output = probe.replay(path, sha, self.x, settings["seeds"])
            np.testing.assert_allclose(logits, output, rtol=0, atol=1e-6)
            with self.assertRaises(ValueError):
                probe.replay(path, sha, self.x, [31])

    def test_incomplete_source_label_inventory_fails(self):
        with self.assertRaises(ValueError):
            probe.fit(self.x, self.labels % 6, self.x, self.panel, probe.CFG)

    def test_selection_never_requests_test_targets(self):
        with self.assertRaises(ValueError):
            probe.development("FEMALE", "test", {})
