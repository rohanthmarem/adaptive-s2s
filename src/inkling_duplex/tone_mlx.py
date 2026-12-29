from collections.abc import Mapping
from dataclasses import dataclass


LABELS = ("neutral", "happy", "sad", "angry")


@dataclass(frozen=True, slots=True)
class Layout:
    width: int = 1024
    rank: int = 8
    size: int = 4096
    vocab: int = 248320
    reserved_start: int = 248044

    def __post_init__(self):
        dimensions = self.width, self.rank, self.size, self.vocab, self.reserved_start
        if any(type(n) is not int or n < 1 for n in dimensions):
            raise ValueError("Expected positive integer readout dimensions")
        if not self.size <= self.reserved_start <= self.vocab < 2**31:
            raise ValueError("Invalid support or reserved vocabulary bounds")


@dataclass(frozen=True, slots=True, eq=False)
class PreparedTone:
    _owner: object
    _gate: object


def code_weights(codes):
    import numpy as np

    values = np.asarray(codes)
    count = len(LABELS)
    if values.ndim == 1 and values.size and values.dtype.kind in "iu":
        if np.any(values < 0) or np.any(values >= count):
            raise ValueError("Unrecognized tone code")
        return np.eye(count, dtype=np.float32)[values]
    if (
        values.ndim != 2
        or not values.shape[0]
        or values.shape[1] != count
        or values.dtype.kind != "f"
        or not np.isfinite(values).all()
        or np.any(values < 0)
        or np.any(values > 1)
        or not np.allclose(values.sum(axis=1, dtype=np.float64), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("Expected integer [batch] codes or normalized [batch, 4] probabilities")
    return values.astype(np.float32, order="C", copy=True)


def _snapshot(state, support, layout):
    import numpy as np

    shapes = {
        "A": (layout.rank, layout.width),
        "b": (layout.rank,),
        "G": (len(LABELS), layout.rank),
        "B": (layout.size, layout.rank),
    }
    if not isinstance(state, Mapping) or set(state) != set(shapes):
        raise ValueError("Expected the four readout parameters A, b, G and B")
    params = {}
    for name, shape in shapes.items():
        value = np.asarray(state[name])
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Expected finite FP32 {name} with shape {shape}")
        params[name] = value.copy(order="C")
    ids = np.asarray(support)
    if (
        ids.dtype != np.int64
        or ids.shape != (layout.size,)
        or np.any(ids < 0)
        or np.any(ids >= layout.reserved_start)
        or len(np.unique(ids)) != layout.size
    ):
        raise ValueError("Expected unique int64 ordinary token IDs in training support order")
    return params, ids.astype(np.int32)


class ToneMLX:
    def __init__(self, state, support, *, static=False, layout=Layout()):
        if type(static) is not bool or not isinstance(layout, Layout):
            raise ValueError("Expected a boolean static flag and a readout layout")
        params, ids = _snapshot(state, support, layout)
        import mlx.core as mx

        self._mx = mx
        self._layout = layout
        self._owner = object()
        codes = mx.array(params["G"])
        self._centered = codes - mx.mean(codes, axis=0)
        projection = mx.array(params["A"]).T
        bias = mx.array(params["b"])
        output = mx.array(params["B"]).T
        indices = mx.array(ids)

        @mx.compile
        def adjust(hidden, base, gate):
            h = hidden.astype(mx.float32)
            if static:
                h = mx.ones_like(h)
            h = h * mx.rsqrt(mx.mean(mx.square(h), axis=-1, keepdims=True) + 1e-6)
            features = mx.tanh(h @ projection + bias)
            delta = (features * gate) @ output
            scores = base.astype(mx.float32)
            updated = mx.take(scores, indices, axis=1) + delta
            return mx.put_along_axis(scores, indices[None, :], updated, axis=1)

        self._adjust = adjust

    def prepare(self, codes):
        weights = self._mx.array(code_weights(codes))
        return PreparedTone(self._owner, weights @ self._centered)

    def _rows(self, array, width):
        mx = self._mx
        if (
            not isinstance(array, mx.array)
            or array.ndim != 2
            or not array.shape[0]
            or array.shape[1] != width
            or array.dtype not in (mx.float16, mx.float32)
        ):
            raise ValueError(f"Expected nonempty FP16 or FP32 MLX rows of width {width}")
        return array.shape[0]

    def __call__(self, hidden, base, tone=None, *, bypass=False):
        if type(bypass) is not bool:
            raise ValueError("Expected a boolean bypass flag")
        if bypass:
            return base
        batch = self._rows(base, self._layout.vocab)
        if self._rows(hidden, self._layout.width) != batch:
            raise ValueError("Hidden and classifier batches must match")
        if not isinstance(tone, PreparedTone) or tone._owner is not self._owner:
            raise ValueError("Prepare tone codes with this head before decoding")
        if tone._gate.shape != (batch, self._layout.rank):
            raise ValueError("Tone and classifier batches must match")
        return self._adjust(hidden, base, tone._gate)

    def argmax(self, hidden, base, tone=None, *, bypass=False):
        return self._mx.argmax(self(hidden, base, tone, bypass=bypass), axis=-1)
