import json
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_s2s.attribute_paths import AttributePaths
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts.v6_nv_gpu import Clips
from scripts.v6_nv_model import PodcastModel
from scripts.v6_nv_width_gpu import expand, fit, predict, reconstruct, training_step


class Synthetic(Clips):
    def __init__(self, seed, hold=False):
        rng = np.random.default_rng(seed)
        self.rows = np.arange(16)
        self.ticks = rng.integers(3, 10, 16)
        self.offsets = np.cumsum(np.r_[0, self.ticks[:-1]])
        self.groups = np.repeat([4, 11], 8)
        self.values = rng.normal(size=(16, 3)).astype(np.float32)
        if hold:
            self.values.fill(0)
        self.frames = torch.from_numpy(
            rng.normal(size=(self.ticks.sum(), 4, 42)).astype(np.float16)
        )
        self.y = torch.from_numpy(self.values)
        self.labels = torch.from_numpy(self.groups)


def setup():
    torch.manual_seed(901)
    cfg = EncoderConfig(width=16, heads=2, layers=2, dropout=0.2)
    old = AttributePaths(
        PodcastModel(StreamingAffect(cfg), train_last=2), "joint"
    ).eval()
    plan = json.loads(Path("experiments/encoder_v6/nv_width.json").read_bytes())
    plan["train"].update(epochs=2, batch=6, activation_recompute_ticks=8)
    plan["settings"] = {
        "continued": {"width": 16, "heads": 2},
        "wide": {"width": 32, "heads": 4},
    }
    return old, plan


def test_checkpointing_preserves_stochastic_gradients():
    old, _ = setup()
    train = Synthetic(7)
    x, mask, _, _ = train.batch([1, 2, 4, 7])
    old.train()

    def grads(threshold):
        old.zero_grad(set_to_none=True)
        torch.manual_seed(87)
        output = training_step(old, x, mask, threshold)
        output.square().mean().backward()
        return output, torch.cat(
            [p.grad.flatten() for p in old.parameters() if p.requires_grad]
        )

    y, g = grads(10**5)
    y2, g2 = grads(1)
    torch.testing.assert_close(y, y2)
    torch.testing.assert_close(g, g2)


def test_train_both_sizes_seal_predictions_and_restore_best(tmp_path):
    parent, plan = setup()
    train, dev, blind = Synthetic(11), Synthetic(18), Synthetic(21, hold=True)
    center = torch.tensor([2.0, 1.0, 2.0])
    scale = torch.tensor([0.42, 0.57, 0.62])
    performance = []
    baseline = predict(parent, dev, center, scale, 6)
    for name in ("continued", "wide"):
        model, drift = expand(parent, train, name, plan)
        assert drift <= plan["initial_equivalence"]["atol"]
        trial = fit(name, model, plan, train, dev, center, scale, tmp_path)
        performance.append(trial)
        assert trial["updates"] == 6 and trial["best"] == max(
            epoch["dev"]["score"] for epoch in trial["curve"]
        )
        trained = reconstruct(parent, name, plan, tmp_path)
        expected = np.load(tmp_path / f"{name}_dev.npz")
        np.testing.assert_array_equal(expected["rows"], dev.rows)
        np.testing.assert_allclose(
            expected["pred"], predict(trained, dev, center, scale, 6)
        )
        assert np.isfinite(predict(trained, blind, center, scale, 6)).all()
        assert not np.array_equal(expected["pred"], baseline)
        np.testing.assert_array_equal(baseline, predict(parent, dev, center, scale, 6))
    assert performance[0]["batches"] == performance[1]["batches"]
    assert performance[0]["trainable"] < performance[1]["trainable"]
    with pytest.raises(ValueError):
        reconstruct(parent, "wide", plan | {"models": []}, tmp_path)
