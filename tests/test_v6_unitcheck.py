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


def test_modal_only_projection_cannot_hide_collapse(units):
    truth = torch.arange(8).view(2, 4)
    logits = torch.zeros(2, 4, 8)
    logits[:, :, 2] = 10
    metrics = units.score(logits, truth)
    assert metrics["top1"] == metrics["shuffled_windows"] == 1 / 8
    assert metrics["top5"] == 5 / 8
    assert metrics["student"]["effective"] == 1.0
    assert metrics["teacher"]["effective"] == pytest.approx(8.0)
