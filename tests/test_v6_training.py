from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def include_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_depth_decay_keeps_all_heads_and_frontend_parameters_once():
    from train_v6 import update_groups

    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    model = StreamingAffect(EncoderConfig(width=32, layers=3))
    extra = torch.nn.Linear(64, 16)
    params = [*model.parameters(), *extra.parameters()]
    assert update_groups(model, params, 1) == [{"params": params, "scale": 1.0}]
    groups = update_groups(model, params, 0.8)
    indexed = [(id(p), group["scale"]) for group in groups for p in group["params"]]
    rates = dict(indexed)
    assert len(rates) == len(indexed) == len(params)
    assert rates[id(extra.weight)] == rates[id(model.head[1].weight)] == 1
    assert rates[id(model.layers[-1].qkv.weight)] == 0.8
    assert rates[id(model.layers[0].qkv.weight)] == pytest.approx(0.8 ** 3)
    assert rates[id(model.down[0].weight)] == pytest.approx(0.8 ** 4)
    with pytest.raises(ValueError):
        update_groups(model, params, 0)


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


def test_speaker_loss_is_conditional_and_keeps_opposing_gradients_separate(tmp_path):
    from train_v6 import SpeakerCritic

    path = tmp_path / "demo.npz"
    ids = ["c_01_a", "c_02_a", "r_01_a", "c_03_a"]
    np.savez(path, ids=ids, classes=[6, 6, 8, 6], train=np.array([1, 1, 1, 0], bool))
    with torch.random.fork_rng():
        torch.manual_seed(19)
        rows = torch.arange(3)
        critic = SpeakerCritic(path, rows, 12)
        x = torch.randn((3, 12), requires_grad=True)
        fit, confusion = critic.objectives(x, torch.tensor([6, 6, 8]), rows)
        fit.backward()
        assert x.grad is None and critic.head.weight.grad.abs().sum() > 0
        critic.zero_grad(set_to_none=True)
        confusion.backward()
        assert x.grad[:2].abs().sum() > 0 and x.grad[2].abs().sum() == 0
        assert all(p.grad is None for p in critic.parameters())
        with pytest.raises(ValueError, match="disjoint"):
            SpeakerCritic(path, torch.arange(4), 12)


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
