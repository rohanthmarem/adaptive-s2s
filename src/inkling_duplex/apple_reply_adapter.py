import math
from contextlib import ExitStack, contextmanager


def projections(backbone, state, options):
    import torch
    from mlx import nn

    rank, alpha = options["rank"], options["alpha"]
    if (
        type(rank) is not int
        or rank < 1
        or not 0 < alpha < math.inf
        or set(state) != {"names", "weights", "rank", "alpha"}
        or state["rank"] != rank
        or state["alpha"] != alpha
    ):
        raise ValueError("Unexpected adapter configuration")
    modules = []
    names = []
    for i, layer in enumerate(backbone.layers):
        kind = "linear_attention" if layer.is_linear else "full_attention"
        paths = options["targets"][kind]
        if len(paths) != 4 or len(set(paths)) != 4 or layer.training:
            raise ValueError("Expected four evaluation projections per block")
        for path in paths:
            parent, name = path.split(".")
            owner = getattr(layer, parent, None)
            projection = getattr(owner, name, None)
            if not isinstance(projection, nn.Linear) or "bias" in projection:
                raise ValueError("Expected an unmodified dense bias-free projection")
            modules.append((owner, name, projection))
            names.append(f"{i}.{path}")
    table = state["weights"]
    if (
        not names
        or names != state["names"]
        or len({id(m[2]) for m in modules}) != len(modules)
        or set(table) != {f"branches.{i}.{key}" for i in range(len(modules)) for key in ("a", "b")}
    ):
        raise ValueError("Missing, reordered or shared projections")
    result = []
    for i, (owner, name, projection) in enumerate(modules):
        out_size, in_size = projection.weight.shape
        matrices = []
        for key, shape in (("a", (rank, in_size)), ("b", (out_size, rank))):
            x = table[f"branches.{i}.{key}"]
            if (
                not isinstance(x, torch.Tensor)
                or x.dtype != torch.float32
                or x.device.type != "cpu"
                or x.shape != shape
                or min(shape) < rank
                or not torch.isfinite(x).all()
            ):
                raise ValueError("Invalid low rank tensor")
            matrices.append(x.detach().contiguous().numpy())
        result.append((owner, name, projection, *matrices))
    return result


def materialize(layers, scale, folded):
    import mlx.core as mx
    from mlx import nn

    class Adapted(nn.Module):
        def __init__(self, original, a, b):
            super().__init__()
            self.base = original
            self.a = mx.array(a)
            self.b = mx.array(b)

        def __call__(self, x):
            out = self.base(x)
            hidden = x @ self.a.astype(x.dtype).T
            return out + ((hidden @ self.b.astype(x.dtype).T) * scale).astype(out.dtype)

    class Folded(nn.Module):
        def __init__(self, original, a, b):
            super().__init__()
            weight = original.weight
            update = (mx.array(b) @ mx.array(a)) * scale
            self.weight = (weight.astype(mx.float32) + update).astype(weight.dtype)
            mx.eval(self.weight)

        def __call__(self, x):
            return x @ self.weight.T

    constructor = Folded if folded else Adapted
    modules = []
    for owner, name, projection, a, b in layers:
        replacement = constructor(projection, a, b)
        replacement.eval()
        replacement.freeze()
        modules.append((owner, name, projection, replacement))
    if folded and not mx.all(mx.stack([mx.isfinite(p.weight).all() for *_, p in modules])).item():
        raise ValueError("Non-finite folded weights")
    return modules


@contextmanager
def connected(backbone, state, options, *, folded=False):
    validated = projections(backbone, state, options)
    replacements = materialize(validated, options["alpha"] / options["rank"], folded)
    with ExitStack() as stack:
        for owner, name, projection, replacement in replacements:
            stack.callback(setattr, owner, name, projection)
            setattr(owner, name, replacement)
        yield len(replacements)
