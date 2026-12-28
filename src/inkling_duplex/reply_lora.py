import math
from contextlib import ExitStack, contextmanager

import torch
from torch import nn
from torch.nn import functional as F


def layout(model, targets):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Expected a frozen language model in evaluation mode")
    modules = {}
    for index, block in enumerate(model.model.layers):
        kind = block.block_type
        paths = targets.get(kind, ())
        if len(paths) != 4 or len(set(paths)) != 4:
            raise ValueError("Missing transformer projections")
        for name in paths:
            try:
                projection = block.get_submodule(name)
            except AttributeError as exc:
                raise ValueError("Missing transformer projection") from exc
            if not isinstance(projection, nn.Linear):
                raise TypeError("Expected a linear projection")
            modules[f"{index}.{name}"] = projection
    if not modules or len(set(modules.values())) != len(modules):
        raise ValueError("Expected independent transformer projections")
    return modules


class LowRank(nn.Module):
    def __init__(self, width, outputs, rank, alpha, generator):
        super().__init__()
        if not 0 < rank <= min(width, outputs) or not 0 < alpha < math.inf:
            raise ValueError("Invalid low rank adapter")
        self.scale = alpha / rank
        bound = 1 / math.sqrt(width)
        self.a = nn.Parameter(
            torch.empty(rank, width, dtype=torch.float32).uniform_(
                -bound, bound, generator=generator
            )
        )
        self.b = nn.Parameter(torch.zeros(outputs, rank, dtype=torch.float32))

    def forward(self, x):
        hidden = F.linear(x, self.a.to(dtype=x.dtype))
        return F.linear(hidden, self.b.to(dtype=x.dtype)) * self.scale

    def add(self, module, inputs, output):
        return output + self(inputs[0]).to(dtype=output.dtype)


class ReplyAdapters(nn.Module):
    def __init__(self, model, options):
        super().__init__()
        self.targets = {kind: tuple(names) for kind, names in options["targets"].items()}
        self.rank = options["rank"]
        self.alpha = options["alpha"]
        modules = layout(model, self.targets)
        self.names = list(modules)
        generator = torch.Generator().manual_seed(options["seed"])
        self.branches = nn.ModuleList(
            LowRank(layer.in_features, layer.out_features, self.rank, self.alpha, generator).to(
                layer.weight.device
            )
            for layer in modules.values()
        )

    @contextmanager
    def connected(self, model):
        modules = layout(model, self.targets)
        if self.names != list(modules):
            raise ValueError("Incompatible adapter paths")
        if getattr(model, "_reply_adapters_connected", False):
            raise RuntimeError("Another adapter is already connected")
        with ExitStack() as stack:
            model._reply_adapters_connected = True
            stack.callback(delattr, model, "_reply_adapters_connected")
            for layer, branch in zip(modules.values(), self.branches, strict=True):
                if (
                    layer.in_features != branch.a.size(1)
                    or layer.out_features != branch.b.size(0)
                    or layer.weight.device != branch.a.device
                ):
                    raise ValueError("Incompatible projection size or device")
                stack.callback(layer.register_forward_hook(branch.add).remove)
            yield self

    def coverage(self):
        gradients = [branch.b.grad for branch in self.branches]
        if any(g is None for g in gradients):
            return [
                g is not None and bool(torch.isfinite(g).all() & g.ne(0).any()) for g in gradients
            ]
        return torch.stack([torch.isfinite(g).all() & g.ne(0).any() for g in gradients]).tolist()

    def export(self):
        return {
            "names": list(self.names),
            "alpha": self.alpha,
            "rank": self.rank,
            "weights": {k: t.detach().cpu().clone() for k, t in self.state_dict().items()},
        }

    def load_export(self, record):
        if (
            self.names != record["names"]
            or self.rank != record["rank"]
            or self.alpha != record["alpha"]
        ):
            raise ValueError("Incompatible low rank settings")
        weights = record["weights"]
        current = self.state_dict()
        if current.keys() != weights.keys() or any(
            value.shape != current[key].shape
            or value.dtype != torch.float32
            or not torch.isfinite(value).all()
            for key, value in weights.items()
        ):
            raise ValueError("Invalid projection weights")
        self.load_state_dict(weights, strict=True)
