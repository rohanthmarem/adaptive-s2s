import pytest
import torch

from adaptive_s2s import gated_wave as wave
from scripts import v6_gated_gpu as training
from scripts import v6_gated_replay as check


@pytest.fixture
def teacher():
    torch.manual_seed(51)
    return (
        wave.GatedContext(
            wave.Geometry(
                stem=8,
                width=16,
                heads=4,
                groups=2,
                kernel=8,
                buckets=8,
                distance=32,
                taps=(1, 2, 3, 4),
                rank=2,
            )
        )
        .eval()
        .requires_grad_(False)
    )


def test_merged_adapter_matches_unmerged_under_prefix_padding_and_reset(teacher):
    x = torch.randn(2, 24, 8)
    model = wave.convert(teacher).eval()
    with torch.no_grad():
        for k, p in model.named_parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.02)
    state = training.weights(model)
    report = check.compare(teacher, state, x, 0.0001)
    assert all(len(row) == 4 for row in report.values())
    assert set(report) == {"merged", "future", "prefix", "reset", "padding", "stream", "reader"}
    assert report["future"] == report["reset"] == [0.0] * 4
    assert all(v < 1e-4 for row in report.values() for v in row)
    assert any(torch.count_nonzero(p) for k, p in state.items() if k.endswith("up.weight"))


@pytest.mark.parametrize("change", ["missing", "shape", "allzero", "nonfinite", "unused"])
def test_incomplete_adaptation_rejected(teacher, change):
    model = wave.convert(teacher)
    values = training.weights(model)
    key = "blocks.0.k.up.weight"
    if change != "allzero":
        for name, value in values.items():
            if name.endswith("up.weight"):
                value.fill_(0.01)
    if change == "missing":
        del values[key]
    elif change == "shape":
        values[key] = values[key].T
    elif change == "nonfinite":
        values[key].fill_(float("inf"))
    elif change == "unused":
        values[key].zero_()
    with pytest.raises(ValueError):
        check.compare(teacher, values, torch.randn(2, 16, 8), 0.001)


def test_tick_boundaries_and_zero_padding(teacher):
    x = torch.randn(2, 20, 8)
    model = wave.convert(teacher)
    for bad in (x[:, :6], x[:, :0], x[0], x[:, :4]):
        with pytest.raises(ValueError):
            check.replay(model, bad)
    with torch.inference_mode():
        loop = check.replay(model, x)
        for a, b in zip(loop, model(x), strict=True):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
