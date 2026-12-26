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


def test_shifted_code_supervision_uses_past_targets_and_skips_warmup():
    from pretrain_v6 import PretrainingHeads, prototypes

    with torch.random.fork_rng():
        torch.manual_seed(12)
        heads = PretrainingHeads(32, 8)
        book, stats = prototypes(torch.randn(512, 96), 8, 12)
        assert stats["active_codes"] == 8
        ticks = torch.randn(2, 12, 32, requires_grad=True)
        pooled = torch.randn(2, 64)
        speech = torch.randn(2, 12, 96)
        middle = torch.randn_like(speech)
        last = torch.randn(2, 768)
        before = heads.loss(ticks, pooled, speech, middle, last, 2, [book, book])
        before.sum().backward()
        assert ticks.grad[:, :2].count_nonzero() == 0
        assert ticks.grad[:, 2:].count_nonzero() > 0
        speech[:, -2:] *= -10
        middle[:, -2:] *= -10
        after = heads.loss(ticks, pooled, speech, middle, last, 2, [book, book])
        torch.testing.assert_close(before, after)
