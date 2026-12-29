import math
from copy import copy

import torch
from torch import nn
from torch.nn import functional as F


_PROJECTIONS = ("v_proj", "o_proj")
_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _attention_layers(lm, indices):
    layers = getattr(getattr(lm, "model", None), "layers", None)
    if (
        not isinstance(lm, nn.Module)
        or not isinstance(layers, nn.ModuleList)
        or any(module.training for module in lm.modules())
        or any(p.requires_grad for p in lm.parameters())
    ):
        raise ValueError("Expected a frozen, evaluation-mode causal language model")
    for i in indices:
        if i >= len(layers) or getattr(layers[i], "block_type", None) != "full_attention":
            raise ValueError(f"Layer {i} must use full attention")
        attention = getattr(layers[i], "self_attn", None)
        v, o = (getattr(attention, name, None) for name in _PROJECTIONS)
        if (
            not isinstance(attention, nn.Module)
            or getattr(attention, "layer_idx", i) != i
            or not isinstance(v, nn.Linear)
            or not isinstance(o, nn.Linear)
            or v.in_features != o.out_features
            or min(v.in_features, v.out_features, o.in_features) < 1
            or o.in_features % v.out_features
            or v.weight.dtype not in _DTYPES
            or o.weight.dtype != v.weight.dtype
            or v.weight.device != o.weight.device
        ):
            raise ValueError(f"Invalid value or output projection at layer {i}")
        yield i, attention


class _LowRank(nn.Module):
    def __init__(self, linear, rank, rng):
        super().__init__()
        self.width = linear.in_features
        self.size = linear.out_features
        options = {"generator": rng, "device": "cpu", "dtype": torch.float32}
        self.A = nn.Parameter(torch.randn(rank, self.width, **options) / math.sqrt(self.width))
        self.B = nn.Parameter(torch.zeros(self.size, rank, device="cpu", dtype=torch.float32))
        self.G = nn.Parameter(torch.randn(4, rank, **options) * 0.02)

    def forward(self, hidden, base, codes, modulation):
        with torch.autocast(hidden.device.type, enabled=False):
            features = F.linear(hidden.float(), self.A)
            offsets = (self.G - self.G.mean(0)).index_select(0, codes)[:, None, :]
            if modulation is not None:
                offsets = offsets * modulation[:, :, None]
            delta = F.linear(features * (1 + offsets), self.B)
            return (delta + base).to(base.dtype)


class _BoundProjection(nn.Module):
    def __init__(self, base, adapter, codes, modulation):
        super().__init__()
        self.base = base
        self.adapter = adapter
        self.codes = codes
        self.modulation = modulation
        self.training = base.training

    def forward(self, hidden):
        if (
            not isinstance(hidden, torch.Tensor)
            or hidden.ndim != 3
            or hidden.shape[0] != len(self.codes)
            or not hidden.shape[1]
            or hidden.shape[2] != self.adapter.width
            or hidden.device != self.codes.device
            or hidden.dtype not in _DTYPES
            or (
                hidden.dtype != self.base.weight.dtype
                and not torch.is_autocast_enabled(hidden.device.type)
            )
            or (self.modulation is not None and self.modulation.shape != hidden.shape[:2])
        ):
            raise ValueError("Expected aligned [batch, time, width] attention inputs")
        return self.adapter(hidden, self.base(hidden), self.codes, self.modulation)


def _view(module, children):
    view = copy(module)
    view._modules = module._modules | children
    return view


class ToneAttention(nn.Module):
    def __init__(self, lm, *, rank=4, seed=0, layers=(19, 23)):
        super().__init__()
        if (
            type(rank) is not int
            or rank not in (4, 8)
            or type(seed) is not int
            or not 0 <= seed < 2**64
            or not isinstance(layers, (tuple, list))
            or not layers
            or any(type(i) is not int or i < 0 for i in layers)
            or len(set(layers)) != len(layers)
        ):
            raise ValueError("Expected rank 4 or 8, an unsigned seed and unique layer indices")
        self.rank = rank
        self.layers = tuple(layers)
        rng = torch.Generator(device="cpu").manual_seed(seed)
        self.projections = nn.ModuleDict(
            {
                f"{i}_{name}": _LowRank(getattr(attention, name), rank, rng)
                for i, attention in _attention_layers(lm, self.layers)
                for name in _PROJECTIONS
            }
        )

    def validate(self, *activations):
        device = next(self.parameters()).device
        bounds = []
        for layer in self.projections.values():
            if (
                layer.A.shape != (self.rank, layer.width)
                or layer.B.shape != (layer.size, self.rank)
                or layer.G.shape != (4, self.rank)
            ):
                raise ValueError("Invalid low-rank parameter shape")
            for p in layer.parameters():
                if p.dtype != torch.float32 or p.device != device:
                    raise ValueError("Expected colocated FP32 adapter parameters")
                bounds.extend(torch.aminmax(p.detach()))
        for tensor in activations:
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.dtype not in _DTYPES
                or tensor.device != device
                or not tensor.numel()
            ):
                raise ValueError("Expected nonempty floating-point activations on adapter device")
            bounds.extend(value.float() for value in torch.aminmax(tensor.detach()))
        if not torch.isfinite(torch.stack(bounds)).all():
            raise ValueError("Nonfinite adapter or activation")

    def bind(self, lm, codes=None, modulation=None, *, enabled=True):
        if type(enabled) is not bool:
            raise ValueError("Expected a boolean enable flag")
        if not enabled:
            return lm
        device = next(self.parameters()).device
        if (
            not isinstance(codes, torch.Tensor)
            or codes.ndim != 1
            or not codes.numel()
            or codes.dtype != torch.long
            or codes.device != device
            or ((codes < 0) | (codes >= 4)).any()
        ):
            raise ValueError("Expected one code in [0, 3] per row on adapter device")
        if modulation is not None:
            if (
                not isinstance(modulation, torch.Tensor)
                or modulation.dtype != torch.bool
                or modulation.device != device
                or modulation.ndim != 2
                or modulation.shape[0] != len(codes)
                or not modulation.shape[1]
            ):
                raise ValueError("Expected a boolean [batch, time] code modulation mask")
            modulation = modulation.clone()
        codes = codes.clone()
        self.validate()
        replacements = {}
        for i, attention in _attention_layers(lm, self.layers):
            projections = {}
            for name in _PROJECTIONS:
                base = getattr(attention, name)
                low_rank = self.projections[f"{i}_{name}"]
                if (
                    base.weight.device != device
                    or base.weight.shape != (low_rank.size, low_rank.width)
                ):
                    raise ValueError("Backbone and adapter projections must match")
                projections[name] = _BoundProjection(base, low_rank, codes, modulation)
            wrapped = _view(attention, projections)
            replacements[str(i)] = _view(lm.model.layers[i], {"self_attn": wrapped})
        layers = _view(lm.model.layers, replacements)
        return _view(lm, {"model": _view(lm.model, {"layers": layers})})
