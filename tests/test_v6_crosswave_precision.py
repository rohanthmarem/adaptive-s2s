from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

from adaptive_s2s import crosswave as wave
from scripts import v6_crosswave_precision as precision


def integer_mm(left, right):
    assert left.dtype == right.dtype == torch.int8
    assert left.is_contiguous() and right.is_contiguous()
    assert left.shape[0] % 32 == 0 and left.shape[0] > 16
    assert left.shape[1] % 8 == right.shape[1] % 8 == 0
    return left.int() @ right.int()


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_scale_uses_direct_double_division_even_on_cuda(device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA scalar division regression needs a GPU")
    x = torch.tensor([[0, -17, 17, 1]], device=device, dtype=torch.float64)
    digits, scale = precision.slice_rows(x)
    assert 17.0 / 127.0 != 17.0 * (1.0 / 127.0)
    assert scale.item() == 17.0 / 127.0
    assert digits[0, 0, :3].tolist() == [0, -127, 127]


def test_zero_sign_and_even_rounding():
    x = torch.tensor([[0] * 6, [127, -127, 1.5, 2.5, -2.5, -3.5]], dtype=torch.float64)
    digits, scale = precision.slice_rows(x)
    assert digits.dtype == torch.int8
    assert digits.shape == (2, 5, 6)
    assert scale.dtype == torch.float64
    assert scale.tolist() == [[1.0], [1.0]]
    assert not digits[0].any()
    assert digits[1, 0].tolist() == [127, -127, 2, 2, -2, -4]
    assert digits[1, 1].tolist() == [0, 0, -64, 64, -64, 64]
    assert not digits[1, 2:].any()


@pytest.mark.parametrize(
    "m,k,n", [(1, 1, 1), (4, 33, 17), (32, 16, 8), (63, 17, 32), (3, 5120, 9)]
)
def test_unpacked_oracle_matches_all_diagonals(m, k, n):
    gen = torch.Generator().manual_seed(296501)
    left = torch.randn((m, 2 * k), generator=gen, dtype=torch.float64)[:, ::2]
    right = torch.randn((k, n), generator=gen, dtype=torch.float64).T
    bias = torch.randn(n, generator=gen, dtype=torch.float64)
    left[0, 0] = -0.37
    left[m // 2, 1:] *= 1e-6
    right[n // 2].mul_(1000000.0)
    lhs, s = precision.slice_rows(left)
    rhs, t = precision.slice_rows(right)
    expected = torch.zeros((m, n), dtype=torch.float64)
    products = []
    for d in range(4, -1, -1):
        exact = sum(lhs[:, i].double() @ rhs[:, d - i].T.double() for i in range(d + 1))
        products.append(exact)
        expected = expected / 128 + exact

    def observe(a, b):
        product = integer_mm(a, b)
        assert torch.equal(product[:m, :n], products.pop(0))
        assert not product[m:].any()
        assert not product[:, n:].any()
        return product

    weight, scale = precision.pack_weight(right)
    actual = precision.project(left, weight, scale, bias, observe)
    assert not products
    assert torch.equal(actual, expected * s * t.T + bias)
    reference = F.linear(left, right, bias)
    tolerance = 3e-10 * left.abs().amax(-1, keepdim=True) * right.abs().amax(-1) * k
    assert ((actual - reference).abs() <= tolerance + 1e-11).all()


def test_exact_bound_and_zero_result():
    assert 5 * 5120 * 127**2 == 412902400
    x = torch.full((3, 5120), 127.0, dtype=torch.float64)
    x[0].neg_()
    x[1].zero_()
    w, s = precision.pack_weight(x)
    assert torch.equal(precision.project(x, w, s, None, integer_mm), x @ x.T)
    with pytest.raises(ValueError):
        precision.pack_weight(torch.zeros(1, 5121, dtype=torch.float64))
    with pytest.raises(ValueError):
        precision.slice_rows(x.float())


def test_cannot_silently_use_cpu_or_unfrozen_model():
    linear = torch.nn.Linear(16, 8).double()
    with pytest.raises(ValueError):
        precision.Packed(linear)
    linear.eval().requires_grad_(False)
    with pytest.raises(ValueError):
        precision.Packed(linear)
    with pytest.raises(ValueError):
        precision.self_test(torch.device("cpu"))


def test_frozen_prefix_matches_independent_eager_cpu():
    shape = wave.Geometry(stem=16, width=8, heads=2, groups=2, kernel=8, rank=2)
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.default_generator.manual_seed(296502)
        core = wave.Context(shape, causal=True).requires_grad_(False).eval().double()
        oracle = precision.Interface(deepcopy(core)).eval()
        wrapped = precision.packed_context(core, product=integer_mm)
        assert not any(
            isinstance(layer, torch.nn.Linear) for layer in wrapped.modules()
        )
        assert (
            sum(isinstance(layer, precision.Packed) for layer in wrapped.modules())
            == 109
        )
        assert wrapped.project.weight.dtype == torch.float64
        frames = torch.randn((2, 12, 16))
        frames[1, 4:] = 0
        counts = torch.tensor([12, 4])
        expected = oracle(frames, counts)
        actual = wrapped(frames, counts)
        for first, last in zip(expected, actual, strict=True):
            assert first.dtype == last.dtype == torch.float32
            assert torch.allclose(first, last, rtol=0.0, atol=1e-6)
            assert not last[1, 4:].any()
        with pytest.raises(ValueError):
            precision.Engine({"xr": wrapped, "x": wrapped})
        with pytest.raises(ValueError):
            wrapped(frames.double(), counts)
