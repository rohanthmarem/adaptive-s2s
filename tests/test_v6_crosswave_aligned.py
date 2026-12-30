from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch import nn

from adaptive_s2s import crosswave as wave
from scripts import v6_crosswave_aligned as aligned
from scripts import v6_crosswave_precision as precision


def multiply(a, b):
    assert a.shape[0] == 1024
    assert a.is_contiguous() and b.is_contiguous()
    assert a.dtype == b.dtype == torch.int8
    return a.int() @ b.int()


def reference(x, layer):
    left, scale = precision.slice_rows(x.flatten(0, -2))
    right, other = precision.slice_rows(layer.weight)
    diagonals = [
        sum(left[:, i].double() @ right[:, d - i].T.double() for i in range(d + 1))
        for d in range(5)
    ]
    actual = torch.zeros_like(diagonals[0])
    for values in reversed(diagonals):
        actual = actual / 128 + values
    result = actual * scale * other.T
    if layer.bias is not None:
        result = result + layer.bias
    return result.view(*x.shape[:-1], -1)


@pytest.mark.parametrize(
    ("batch", "steps", "bias"),
    [(1, 1, True), (4, 17, False), (3, 128, True), (1, 1023, True), (4, 256, False)],
)
def test_fixed_geometry_pads_only_under_the_last_row(batch, steps, bias):
    rng = torch.Generator().manual_seed(94322)
    layer = (
        nn.Linear(16, 24, bias=bias, dtype=torch.float64).eval().requires_grad_(False)
    )
    layer.weight[0].fill_(-127.0)
    layer.weight[-1].zero_()
    x = torch.randn((batch, steps, 32), dtype=torch.float64, generator=rng)[:, :, ::2]
    x[0, 0].zero_()
    if steps > 1:
        x[0, 1].mul_(1e-6)
        x[-1, -1].fill_(127.0)
    w = x.clone()
    calls = []

    def checked(a, b):
        assert not a[batch * steps :].any()
        calls.append(a.shape[1])
        return multiply(a, b)

    module = aligned.FixedRows(layer, checked).eval()
    with patch.object(precision.F, "pad", side_effect=AssertionError):
        out = module(x)
    assert calls == [80, 64, 48, 32, 16]
    assert out.shape == (*x.shape[:2], 24)
    assert out.numel() * 8 == out.untyped_storage().nbytes()
    assert torch.equal(out, reference(w, layer))
    assert torch.equal(x, w)


@pytest.mark.parametrize(
    "shape", [(0, 16), (1025, 16), (257, 4, 16), (4, 32), (1, 2, 3, 16), (16,)]
)
def test_invalid_rows_do_not_reach_matmul(shape):
    layer = nn.Linear(16, 8, dtype=torch.float64).eval().requires_grad_(False)
    module = aligned.FixedRows(layer, lambda *x: pytest.fail("matmul")).eval()
    with pytest.raises(ValueError):
        module(torch.zeros(shape, dtype=torch.float64))


def test_no_grad_and_precision_guards():
    layer = nn.Linear(16, 8, dtype=torch.float64).eval().requires_grad_(False)
    module = aligned.FixedRows(layer, multiply)
    x = torch.zeros((2, 16), dtype=torch.float64)
    with pytest.raises(ValueError):
        module(x)
    with pytest.raises(ValueError):
        module.eval()(x.float())
    with pytest.raises(ValueError):
        module(x.requires_grad_())


def test_all_context_projections_align_and_preserve_four_frame_masking():
    torch.manual_seed(769)
    shape = wave.Geometry(
        stem=8, width=16, heads=2, kernel=4, groups=2, taps=(1, 2, 3, 4)
    )
    native = wave.Context(shape, causal=True).double().eval().requires_grad_(False)
    prior = precision.packed_context(deepcopy(native), lambda a, b: a.int() @ b.int())
    model = aligned.context(native, multiply)
    assert sum(type(x) is aligned.FixedRows for x in model.modules()) == 25
    assert not any(isinstance(x, nn.Linear) for x in model.modules())
    frames = torch.randn(2, 12, 8)
    lengths = torch.tensor([12, 4])
    expected = prior(frames, lengths)
    value = model(frames, lengths)
    for a, b in zip(value, expected, strict=True):
        assert torch.equal(a, b)
        assert not a[1, 4:].any()
    frames[:, 4:] = torch.randn_like(frames[:, 4:])
    for a, b in zip(value, model(frames, lengths), strict=True):
        assert torch.equal(a[:, :4], b[:, :4])


def test_changed_snapshot_on_second_construction_rejected():
    from scripts import v6_crosswave_export as export

    events = []
    with (
        patch.object(export, "_configure"),
        patch.object(export, "_runtime", return_value={}),
        patch.object(
            export, "_fresh_oracle", return_value={s: s for s in export.SEEDS}
        ),
        patch.object(
            export,
            "compare",
            side_effect=lambda seed, m, d: events.append(("oracle", seed, m)),
        ),
        patch.object(aligned, "_engine", side_effect=["gpuA", "gpuB"]),
        patch.object(
            export, "_reload", side_effect=ValueError("changed reload")
        ) as check,
    ):
        with pytest.raises(ValueError, match="changed reload"):
            aligned.prepare("base", "path", "f" * 64, {})
    assert events == [("oracle", s, "gpuA") for s in export.SEEDS]
    assert check.call_args.args[1] == "gpuB"
