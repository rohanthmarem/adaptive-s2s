from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def include_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_warp_cannot_draw_features_from_padding():
    from train_v6 import warp

    with torch.random.fork_rng():
        frames = torch.ones((12, 128, 42))
        frames[:, 68:] = 100
        mask = torch.arange(32)[None].expand(12, -1) < 17
        values, selected = warp(frames, mask, 1.2)
        active = selected.repeat_interleave(4, 1)
        torch.testing.assert_close(values[active], torch.ones_like(values[active]), atol=0.001, rtol=0)
        assert values[~active].count_nonzero() == 0
        clean, valid = warp(frames, mask, 0)
        assert clean is frames and valid is mask


def test_teacher_rejects_mixed_train_and_test_before_fitting():
    from v6_soft import training_posteriors

    with pytest.raises(ValueError, match="Test clips"):
        training_posteriors([dict(split="test")], np.zeros((1, 768)))
