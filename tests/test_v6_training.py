from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def include_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_retime_teacher_uses_valid_audio_and_repeats_single_tick():
    from train_v6 import retime

    targets = torch.tensor([[[1.0], [4.0], [99.0], [99.0]], [[3.0], [99.0], [99.0], [99.0]]])
    before = torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.bool)
    after = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    actual = retime(targets, before, after)
    torch.testing.assert_close(actual.squeeze(-1), torch.tensor([[1., 2., 3., 4.], [3., 3., 0., 0.]]))


def test_preservation_targets_ignore_held_out_audio():
    from train_v6 import Retention

    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    model = StreamingAffect(EncoderConfig(width=32, layers=2))
    features = torch.randn(4, 12, 42)
    features[1] = torch.nan
    valid = torch.ones(4, 3, dtype=torch.bool)
    valid[2, -1] = False
    ids = torch.tensor([0, 2, 3])
    obj = Retention(model, features, valid, ids, 2)
    assert model.training
    assert not obj.targets[1].any() and not obj.targets[2, 2].any()
    assert obj.center.isfinite().all()
    h = obj.targets[ids].float()
    loss = obj.loss(h, valid[ids], valid[ids], ids)
    assert loss.item() == pytest.approx(0., abs=1e-5)
    h = h.roll(1, 0).requires_grad_()
    shifted = obj.loss(h, valid[ids], valid[ids], ids)
    assert shifted > 0.1
    shifted.backward()
    assert h.grad.isfinite().all() and not h.grad[1, 2].any()


def test_conversation_rehearsal_only_uses_the_initial_encoders_training_set(tmp_path):
    from train_v6 import Rehearsal

    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    model = StreamingAffect(EncoderConfig(width=16, layers=1, dropout=0.0)).train()
    path = tmp_path / "training.npz"
    data = np.random.default_rng(1).integers(-80, 80, (5, 64, 4, 42), dtype=np.int8)
    np.savez(path, x=data, index_sha="index", split="train")
    with pytest.raises(ValueError, match="pretraining"):
        Rehearsal(model, path, "other", 5, 17)
    obj = Rehearsal(model, path, "index", 5, 17)
    assert model.training and not obj.anchor.targets.requires_grad
    assert obj.loss(model, 3).item() == pytest.approx(0, abs=1e-5)
    with torch.no_grad():
        model.frame[0].weight.neg_()
    loss = obj.loss(model, 3)
    assert loss.item() > 0.05
    loss.backward()
    assert torch.isfinite(model.frame[0].weight.grad).all()
    np.savez(path, x=data, index_sha="index", split="test")
    with pytest.raises(ValueError, match="pretraining"):
        Rehearsal(model, path, "index", 5, 17)


def test_gain_views_follow_training_offsets_and_leave_padding_unchanged(tmp_path):
    from train_v6 import GainViews

    path = tmp_path / "gain.npz"
    raw = np.full((1, 12, 42), 32, dtype=np.int8)
    raw[:, 8:] = -32
    np.savez(path, gain_views=raw, gain_modes=["quiet"], ticks=[2, 1, 1], train=[True, False, True])
    with pytest.raises(ValueError, match="training-only"):
        GainViews(path, torch.tensor([1]), 1, 17)
    ids = torch.tensor([2, 0])
    views = GainViews(path, ids, 1, 17)
    valid = torch.tensor([[True, False], [True, True]])
    augmented = views.augment(torch.zeros(2, 8, 42), valid, ids)
    assert (augmented[0, :4] == -32 / 31.75).all()
    assert (augmented[0, 4:] == 0).all()
    assert (augmented[1] == 32 / 31.75).all()


def test_waveform_gain_controls_target_level_without_changing_pitch_or_clipping():
    from v6_gain import level, scale

    signal = np.sin(np.arange(16000) * 0.2).astype(np.float32) * 0.3
    quiet = scale(signal, "rms44")
    assert level(quiet) == pytest.approx(-44)
    assert quiet.dtype == np.float32
    np.testing.assert_allclose(quiet / quiet.max(), signal / signal.max(), atol=1e-6)
    assert np.abs(scale(signal, "up12")).max() <= 1.0
    assert not np.any(scale(np.zeros(64, np.float32), "rms30"))


def test_relational_alignment_respects_delay_and_ignores_constant_channel_offsets():
    from pretrain_v6 import relational_loss

    with torch.random.fork_rng():
        torch.manual_seed(92)
        x = torch.randn(12, 10, 8)
        pooled = torch.randn(12, 6)
        ticks = torch.roll(x, 2, 1) + torch.randn(12, 1, 8)
        shifted = pooled + torch.randn(1, 6)
        loss = relational_loss(ticks, shifted, x, x, pooled, 2)
        torch.testing.assert_close(loss, torch.zeros(2))
        bad = relational_loss(ticks.requires_grad_(), shifted.roll(1, 0), x, x, pooled, 0)
        assert (bad > 0).all()
        bad.sum().backward()
        assert ticks.grad.isfinite().all()


def test_teacher_mask_blanks_whole_ticks_and_tracks_requested_probability():
    from pretrain_v6 import mask_input

    with torch.random.fork_rng():
        torch.manual_seed(7)
        x = torch.ones(128, 256, 4)
        center = torch.arange(4) - 4
        assert mask_input(x, center, 0) is x
        y = mask_input(x, center, 0.18).unflatten(1, (64, 4))
        covered = (y == center).all(-1)
        assert (covered.all(2) == covered.any(2)).all()
        assert abs(covered.float().mean().item() - 0.18) < 0.03
        with pytest.raises(ValueError):
            mask_input(x, center, 1)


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
        training_posteriors([{"split": "test"}], np.zeros((1, 768)))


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


def test_coaching_windows_keep_real_timing_and_skip_hidden_emotion_logits(tmp_path):
    from train_v6 import Timeline

    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    rng = np.random.default_rng(17)
    device = torch.device("cpu")
    path = tmp_path / "training.npz"
    data = {
        "split": "train", "events": rng.integers(-1, 2, (10, 54, 5), dtype=np.int8),
        "windows": rng.integers(-50, 50, (10, 256, 42), dtype=np.int8),
        "turns": rng.integers(-50, 50, (9, 400, 42), dtype=np.int8),
        "lengths": np.arange(92, 101), "shift": np.arange(9) % 2, "lag": 2, "burn_in": 8,
    }
    np.savez(path, **data)
    model = StreamingAffect(EncoderConfig(width=32, layers=1, dropout=0.0))
    task = Timeline(path, device, 19, model.cfg.width)
    loss = task.loss(model, 3)
    loss.backward()
    assert torch.isfinite(loss) and model.down[0].weight.grad.abs().sum() > 0
    assert model.head[-1].weight.grad is None and model.listener[-1].weight.grad is None
    assert task.turn.weight.grad.abs().sum() > 0 and task.local.weight.grad.abs().sum() > 0
    for invalid in [{"split": "test"}, {"lag": 0}, {"burn_in": 0}, {"lengths": np.ones(9) * 101},
                    {"events": data["events"][:, :-1]}, {"shift": np.ones(9)}]:
        np.savez(path, **(data | invalid))
        with pytest.raises(ValueError):
            Timeline(path, device, 19, model.cfg.width)


@pytest.mark.parametrize("depth", [1, 3])
def test_freezing_preserves_prefix_and_adapter_is_causal(depth):
    from dataclasses import asdict

    from train_v6 import freeze_prefix, initialize

    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    reference = StreamingAffect(EncoderConfig(width=32, layers=3)).eval()
    state = {"config": asdict(reference.cfg), "weights": reference.state_dict()}
    state["config"].pop("pool_width")
    model = StreamingAffect(EncoderConfig(width=32, layers=3, pool_width=64))
    initialize(model, state)
    x = torch.randn(3, 48, 42)
    valid = (torch.arange(12) < 8)[None].expand(3, -1)
    model.eval()
    torch.testing.assert_close(model(x, valid), reference(x, valid))
    fixed = freeze_prefix(model, depth)
    model.train()
    for part in fixed:
        part.eval()
    assert not model.layers[0].training and not model.down.training
    assert model.layers[-1].training == (depth != 3)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=0.002)
    for _ in range(2):
        opt.zero_grad()
        logits, listener, _ = model(x, valid)
        (logits + listener).square().mean().backward()
        opt.step()
    assert all(p.grad is None for part in fixed for p in part.parameters())
    model.eval()
    assert not torch.allclose(model(x, valid)[0], reference(x, valid)[0])
    assert (torch.equal(model.encode(x)[0], reference.encode(x)[0])) == (depth == 3)
    torch.testing.assert_close(model(x, valid), model(x[:, :32], valid[:, :8]))
    with pytest.raises(ValueError):
        freeze_prefix(model, 4)
    with pytest.raises(ValueError):
        initialize(model, {"config": state["config"], "weights": {}})


@pytest.mark.parametrize("invalid", [{"pool_width": 384}, {"frozen_layers": 9}, {"timeline": "train.npz"}, {"history_weight": 1}, {"contrast_weight": 1}])
def test_ssl_only_rejects_ignored_readout_options(invalid):
    from argparse import Namespace

    from pretrain_v6 import pretrain

    args = {"pool_width": 0, "frozen_layers": 0, "timeline": None, "pretrain_only": True, "history_weight": 0, "contrast_weight": 0}
    with pytest.raises(ValueError, match="fine-tuning"):
        pretrain(Namespace(**(args | invalid)))


def test_cross_speaker_contrast_rewards_same_labels_and_skips_missing_peers():
    from train_v6 import cross_speaker_loss

    speaker = torch.tensor([0, 0, 1, 1, 2])
    label = torch.tensor([0, 1, 0, 1, 1])
    corpus = torch.tensor([6, 6, 6, 6, 8])
    z = torch.tensor([[2., 0.], [0., 1.], [0.8, 0.4], [0.2, 1.0], [0., 5.]], requires_grad=True)
    positive = cross_speaker_loss(z, speaker, label, corpus)
    negative = cross_speaker_loss(z, speaker, torch.tensor([0, 1, 1, 0, 1]), corpus)
    assert 0 <= positive < negative
    positive.backward()
    assert z.grad.isfinite().all() and z.grad[:4].abs().sum() > 0
    assert z.grad[4].abs().sum() == 0
    assert cross_speaker_loss(z, speaker * 0, label, corpus).item() == 0
    assert cross_speaker_loss(z, speaker, torch.arange(5), corpus).item() == 0


def test_contrast_training_rejects_speakers_who_cross_splits(tmp_path):
    from train_v6 import speaker_indices

    path = tmp_path / "overlap.npz"
    np.savez(path, ids=["x_01_a", "x_01_b", "x_02_a"], classes=[6, 6, 6],
             train=np.array([True, False, True]))
    with pytest.raises(ValueError, match="disjoint"):
        speaker_indices(path, torch.tensor([0, 2]))
