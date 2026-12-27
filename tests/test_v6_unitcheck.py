from pathlib import Path

import pytest
import torch


@pytest.fixture
def units(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_unitcheck

    return v6_unitcheck


def test_shifted_control_preserves_frame_order_in_odd_window_count(units):
    truth = torch.tensor([[0, 1, 2], [0, 2, 1], [0, 3, 4]])
    logits = torch.nn.functional.one_hot(truth, 8).float() * 10
    metrics = units.score(logits, truth)
    assert metrics["frames"] == 9
    assert metrics["top1"] == 1
    assert metrics["shuffled_windows"] == pytest.approx(1 / 3)
    assert metrics["student"]["unique"] == 5
    assert metrics["teacher"] == metrics["student"]
    with pytest.raises(ValueError):
        units.score(logits, truth[:, 1:])


def test_timing_controls_cannot_use_clip_or_recording_identity(units):
    truth = torch.arange(8).view(8, 1).expand(-1, 6)
    logits = torch.nn.functional.one_hot(truth, 8).float()
    score = units.score(logits, truth, recordings=2)
    assert score["top1"] == score["shifted_time"] == 1
    assert score["within_recording"] == 0
    assert score["recording_top1"] == [1, 1]
    repeated = truth // 4
    scores = units.score(torch.nn.functional.one_hot(repeated, 8).float(), repeated, recordings=2)
    assert scores["within_recording"] == 1 and scores["shuffled_windows"] == 0
    with pytest.raises(ValueError):
        units.score(logits, truth, recordings=3)


def test_modal_only_projection_cannot_hide_collapse(units):
    truth = torch.arange(8).view(2, 4)
    logits = torch.zeros(2, 4, 8)
    logits[:, :, 2] = 10
    metrics = units.score(logits, truth)
    assert metrics["top1"] == metrics["shuffled_windows"] == 1 / 8
    assert metrics["top5"] == 5 / 8
    assert metrics["student"]["effective"] == 1.0
    assert metrics["teacher"]["effective"] == pytest.approx(8.0)


def test_freeze_and_refit_applies_the_delay_only_once(units):
    from v6_unitfit import hidden_examples

    class Echo:
        def encode(self, x):
            return x[:, ::4], ()

    x = torch.arange(5).view(1, 5, 1, 1).expand(1, -1, 4, -1).float()
    target = torch.eye(5).unsqueeze(0)
    book = {"lag": 2, "means": [0, 0], "scales": [1, 1], "books": [target[0], target[0]]}
    inputs, ids = hidden_examples(Echo(), book, [[x * 31.75, target, target.flip(1)]])
    assert inputs.flatten().tolist() == [2, 3, 4]
    assert ids.tolist() == [[0, 4], [1, 3], [2, 2]]


def test_refitted_projection_needs_only_raw_encoder_states(units):
    from v6_unitfit import train_projection

    x = torch.eye(4).repeat(256, 1) * 3 + 8
    label = torch.arange(4).repeat(256)
    expected = torch.stack((label, 3 - label), 1)
    fitted, losses = train_projection(x, expected, 4, 80)
    scores = units.AcousticUnits(**fitted, lag=0).logits(x)
    assert losses[-1] < losses[0] * 0.5
    torch.testing.assert_close(scores.argmax(2), expected)


def test_preallocated_windows_preserve_shard_order_and_reject_truncated_streams(units):
    from v6_unitfit import hidden_examples

    class Echo:
        def encode(self, x):
            return x[:, ::4], ()

    x = torch.arange(52 * 4).view(52, 4, 1, 1).expand(-1, -1, 4, -1).float()
    labels = torch.eye(4).expand(52, 4, 4)
    book = {
        "lag": 1,
        "means": [0, 0],
        "scales": [1, 1],
        "books": [labels[0], labels[0]],
    }
    blocks = [
        (x[t] * 31.75, labels[t], labels[t].flip(1))
        for t in (slice(49), slice(49, None))
    ]
    features, targets = hidden_examples(Echo(), book, iter(blocks), windows=52)
    torch.testing.assert_close(features[:, 0], x[:, 1:, 0, 0].reshape(-1))
    assert targets[:, 0].tolist() == [0, 1, 2] * 52
    for wrong in [49, 53]:
        with pytest.raises(ValueError):
            hidden_examples(Echo(), book, iter(blocks), windows=wrong)
