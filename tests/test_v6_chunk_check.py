import pytest
import torch

from adaptive_s2s.chunk_teacher import Geometry, OfflineContext, convert
from scripts import v6_chunk_check as check


def stack():
    torch.manual_seed(51283)
    return convert(
        OfflineContext(
            Geometry(width=12, stem=8, heads=3, prefix=2, history=2, kernel=5, groups=3, rank=3)
        )
    ).eval()


def test_checks_cover_all_taps_and_memory_pressure_beyond_retention():
    context = stack()
    x = torch.randn(1, 24, 8)
    out = check.compare(context, x)
    assert set(out) == {"merge", "roll", "prefix", "padding", "reset", "changed_future"}
    assert max(out.values()) < 1e-5


def test_measures_real_drift_in_a_nonfinal_layer(monkeypatch):
    context = stack()
    original = context.step

    def broken(x, memory):
        (lower, mid, top), state = original(x, memory)
        return (lower + 0.5, mid, top), state

    monkeypatch.setattr(context, "step", broken)
    out = check.compare(context, torch.randn(1, 24, 8))
    assert out["roll"] == pytest.approx(0.5, abs=1e-5)


def test_refuse_short_vectors_or_incomplete_ticks():
    with pytest.raises(ValueError):
        check.compare(stack(), torch.randn(1, 8, 8))
    with pytest.raises(ValueError):
        check.compare(stack(), torch.randn(1, 21, 8))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0.00041])
def test_unsafe_errors_cannot_be_certified(value):
    with pytest.raises(ValueError):
        check.validate(
            0.00021, {"stream": value}, {"offline_error": 0.0003, "fp32_chunk_error": 0.0004}
        )


def test_apply_offline_tolerance_independently():
    caps = {"offline_error": 0.0003, "fp32_chunk_error": 0.0004}
    check.validate(0.00028, {"active": 0.00037}, caps)
    with pytest.raises(ValueError):
        check.validate(0.00034, {"active": 0.0002}, caps)
