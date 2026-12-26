from pathlib import Path

import pytest
import torch


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_tone_window

    return v6_tone_window


@pytest.mark.parametrize("width", [1, 2, 4, 8, 16])
def test_trailing_mean_is_prefix_consistent_without_left_padding_bias(module, width):
    x = torch.arange(84).reshape(2, 7, 6).float()
    expected = torch.stack([x[:, max(0, i-width+1):i+1].mean(1) for i in range(7)], dim=1)
    torch.testing.assert_close(module.trailing(x, width), expected)
    torch.testing.assert_close(module.trailing(x[:, :4], width), expected[:, :4])
    with pytest.raises(ValueError):
        module.trailing(x, 0)


def test_window_probe_cannot_select_from_test_data(module):
    with pytest.raises(ValueError):
        module.choose({"split": "test"})


@pytest.mark.parametrize("width", [4, 32])
def test_very_old_history_cannot_shift_the_current_tone_window(module, width):
    x = torch.linspace(1.0, 6.0, 7500)[None, :, None].repeat(1, 1, 8)
    future = x.clone()
    future[:, :-width] *= -9
    expected = x[:, -width:].mean(1)
    torch.testing.assert_close(module.trailing(x, width)[:, -1], expected, atol=2e-6, rtol=0)
    torch.testing.assert_close(module.trailing(future, width)[:, -1], expected, atol=2e-6, rtol=0)
    assert module.trailing(x[:, :0], width).shape == (1, 0, 8)
