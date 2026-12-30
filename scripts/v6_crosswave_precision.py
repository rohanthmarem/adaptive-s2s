from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from scripts import v6_crosswave_pool as pool

DIGITS = 5
BASE = 128
MAX_K = 5120
MAX_SUM = 412902400


def slice_rows(matrix):
    if (
        matrix.dtype != torch.float64
        or matrix.ndim != 2
        or not matrix.numel()
        or matrix.shape[1] > MAX_K
    ):
        raise ValueError("Expected nonempty FP64 rows up to 5120 columns")
    scale = matrix.abs().amax(dim=1, keepdim=True) / matrix.new_full((), 127)
    scale = torch.where(scale == 0, 1.0, scale)
    residual = matrix / scale
    pieces = []
    for i in range(DIGITS):
        value = residual.round()
        pieces.append(value.to(torch.int8))
        if i + 1 < DIGITS:
            residual = (residual - value) * BASE
    return torch.stack(pieces, dim=1), scale


def pack_weight(matrix):
    digits, scale = slice_rows(matrix)
    n, _, k = digits.shape
    if (k % 8) or (n % 8):
        digits = F.pad(digits, (0, -k % 8, 0, 0, 0, -n % 8))
    return digits.flip(1).permute(1, 2, 0).contiguous(), scale.T.contiguous()


def project(matrix, weight, scale, bias, product):
    digits, row_scale = slice_rows(matrix)
    m, _, k = digits.shape
    n = scale.shape[1]
    if weight.dtype != torch.int8 or weight.shape != (
        DIGITS,
        k + (-k % 8),
        n + (-n % 8),
    ):
        raise ValueError("Packed affine shape or precision changed")
    if m % 32 or k % 8:
        digits = F.pad(digits, (0, -k % 8, 0, 0, 0, -m % 32))
    rows, _, width = digits.shape
    columns = weight.shape[2]
    acc = None
    for count in range(DIGITS, 0, -1):
        left = digits[:, :count].reshape(rows, count * width).contiguous()
        right = weight[-count:].view(count * width, columns)
        value = product(left, right)
        if value.dtype != torch.int32 or value.shape != (rows, columns):
            raise ValueError("Expected exact signed 32-bit diagonal products")
        term = value[:m, :n].double()
        acc = term if acc is None else acc / BASE + term
    result = acc * row_scale * scale
    return result if bias is None else result + bias


class Packed(nn.Module):
    def __init__(self, source, product=None, keep_weight=False):
        super().__init__()
        if (
            type(source) is not nn.Linear
            or source.training
            or any(
                v.dtype != torch.float64 or v.requires_grad for v in source.parameters()
            )
            or (product is None and not source.weight.is_cuda)
        ):
            raise ValueError("Expected a frozen FP64 projection on CUDA")
        self.product = torch._int_mm if product is None else product
        self.width = source.in_features
        digits, scale = pack_weight(source.weight)
        self.register_buffer("digits", digits)
        self.register_buffer("scale", scale)
        self.register_buffer(
            "bias", None if source.bias is None else source.bias.detach()
        )
        if keep_weight:
            self.register_buffer("weight", source.weight.detach())

    def forward(self, x):
        if self.training or x.requires_grad or x.shape[-1] != self.width:
            raise ValueError("Packed XLS-R projections are inference-only")
        result = project(
            x.reshape(-1, self.width), self.digits, self.scale, self.bias, self.product
        )
        return result.view(*x.shape[:-1], -1)


class Interface(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core
        self.shape = core.shape
        self.causal = core.causal

    @property
    def project(self):
        return self.core.project

    @property
    def blocks(self):
        return self.core.blocks

    def forward(self, frames, lengths=None):
        if frames.dtype != torch.float32 or self.training:
            raise ValueError("Expected FP32 frame input for a frozen FP64 context")
        return tuple(t.float() for t in self.core(frames.double(), lengths))


def packed_context(core, product=None):
    core.project = Packed(core.project, product, keep_weight=True)
    for block in core.blocks:
        for name in block.projections:
            setattr(block, name, Packed(getattr(block, name), product))
    return Interface(core).eval()


class Engine(pool.Engine):
    def _check(self):
        if self.guard is not None:
            self.guard()
        if (
            torch.is_autocast_enabled("cuda")
            or torch.is_autocast_enabled("cpu")
            or self.device != torch.device("cuda:0")
            or self.shape.taps != pool.TAPS
        ):
            raise ValueError("Expected native packed precision on cuda:0")
        for model in self.models.values():
            modules = list(model.modules())
            weights = [layer for layer in modules if isinstance(layer, Packed)]
            if (
                type(model) is not Interface
                or model.shape != self.shape
                or not model.causal
                or any(m.training or isinstance(m, nn.Linear) for m in modules)
                or len(weights) != 1 + 6 * self.shape.depth
                or any(layer.product is not torch._int_mm for layer in weights)
                or any(
                    p.requires_grad
                    or p.device != self.device
                    or p.dtype != torch.float64
                    for p in model.parameters()
                )
                or any(
                    p.requires_grad
                    or p.device != self.device
                    or p.dtype
                    != (torch.int8 if name.endswith(".digits") else torch.float64)
                    for name, p in model.named_buffers()
                )
            ):
                raise ValueError("Invalid packed FP64 causal XLS-R encoder")


@torch.inference_mode()
def self_test(device):
    if (
        device != torch.device("cuda:0")
        or torch.cuda.get_device_capability(device) != (7, 5)
        or torch.cuda.get_device_name(device) != "Tesla T4"
    ):
        raise ValueError("Expected the assigned Tesla T4")
    if DIGITS * MAX_K * 127**2 != MAX_SUM or MAX_SUM >= 2**31:
        raise ValueError("No safe integer diagonal bound")
    gen = torch.Generator().manual_seed(296501)
    worst = 0.0
    shapes = ((1, 5, 3), (4, 512, 24), (33, 1279, 17), (64, 5120, 32))
    for m, k, n in shapes:
        x = torch.randn((m, k * 2), dtype=torch.float64, generator=gen).to(device)[
            :, ::2
        ]
        w = torch.randn((k, n), dtype=torch.float64, generator=gen).to(device).T
        w[0].zero_()
        x[0].mul_(-1e6)
        w[-1].mul_(1e-6)
        if m > 1:
            x[-1].zero_()
        if m > 2:
            x[1].fill_(127.0)
            w[1].fill_(-127.0)
        a, s = slice_rows(x.cpu())
        b, t = slice_rows(w.cpu())
        expected = torch.zeros((m, n), dtype=torch.float64)
        for d in reversed(range(DIGITS)):
            exact = sum(a[:, i].double() @ b[:, d - i].T.double() for i in range(d + 1))
            expected = expected / BASE + exact
        z, scale = pack_weight(w)
        actual = project(x, z, scale, None, torch._int_mm).cpu()
        if not torch.equal(actual, expected * s * t.T):
            raise ValueError(
                "Integer projections disagree with the unpacked CPU reference"
            )
        native = F.linear(x.cpu(), w.cpu())
        error = (actual - native).abs() / (s * t.T * (127**2 * k))
        if not error.isfinite().all() or error.max() > 3e-10:
            raise ValueError("Unexpected signed-digit reconstruction error")
        worst = max(worst, error.max().item())
    return {
        "shapes": len(shapes),
        "maximum_int32_bound": MAX_SUM,
        "worst_normalized": worst,
    }
