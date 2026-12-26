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
