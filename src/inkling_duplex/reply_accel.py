import os
from copy import copy
from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace


_GROUP = 64
_BITS = 8
_VALIDATION_ELEMENTS = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class PackingCost:
    dense_bytes: int
    packed_bytes: int
    pack_s: float


class Q8Embedding:
    def __init__(self, embedding):
        if os.environ.get("MLX_ENABLE_TF32") != "0":
            raise RuntimeError("Start a fresh process with MLX_ENABLE_TF32=0 before MLX imports")
        import mlx.core as mx

        start = perf_counter()
        weight = getattr(embedding, "weight", None)
        if (
            not callable(embedding)
            or not isinstance(weight, mx.array)
            or weight.ndim != 2
            or not all(weight.shape)
            or weight.shape[1] % _GROUP
            or weight.dtype != mx.float16
        ):
            raise ValueError("Expected a dense FP16 embedding with width divisible by 64")
        vocab, width = weight.shape
        rows = max(1, _VALIDATION_ELEMENTS // width)
        for first in range(0, vocab, rows):
            if not mx.all(mx.isfinite(weight[first : first + rows])).item():
                raise FloatingPointError("Nonfinite dense embedding")
        packed, scales, biases = mx.quantize(weight, group_size=_GROUP, bits=_BITS, mode="affine")
        if (
            packed.shape != (vocab, width * _BITS // 32)
            or packed.dtype != mx.uint32
            or scales.shape != (vocab, width // _GROUP)
            or biases.shape != scales.shape
            or scales.dtype != weight.dtype
            or biases.dtype != weight.dtype
        ):
            raise ValueError("Unexpected MLX affine packing layout")
        scales_ok = mx.all(mx.isfinite(scales))
        biases_ok = mx.all(mx.isfinite(biases))
        mx.eval(packed, scales, biases, scales_ok, biases_ok)
        if not scales_ok.item() or not biases_ok.item():
            raise FloatingPointError("Nonfinite quantized embedding parameters")
        self._mx = mx
        self._embedding = embedding
        self._width = width
        self._packed = packed, scales, biases
        self.cost = PackingCost(
            weight.nbytes, sum(a.nbytes for a in self._packed), perf_counter() - start
        )

    def __call__(self, ids):
        return self._embedding(ids)

    def as_linear(self, hidden):
        mx = self._mx
        if (
            not isinstance(hidden, mx.array)
            or hidden.ndim != 2
            or not hidden.shape[0]
            or hidden.shape[1] != self._width
            or hidden.dtype not in (mx.float16, mx.float32)
        ):
            raise ValueError("Expected nonempty FP16 or FP32 hidden rows of embedding width")
        return mx.quantized_matmul(
            hidden, *self._packed, transpose=True, group_size=_GROUP, bits=_BITS, mode="affine"
        )


@dataclass(frozen=True, slots=True, eq=False)
class _OutputView:
    backbone: object
    embed_tokens: Q8Embedding

    def __call__(self, ids, *, cache):
        return self.backbone(ids, cache=cache)


def q8_generator(generator):
    from scripts.v6_tone_generate import ToneGenerator

    if type(generator) is not ToneGenerator:
        raise TypeError("Expected a ToneGenerator before any scheduling wrapper")
    text = generator._text
    model = text.model
    weight = getattr(model.embed_tokens, "weight", None)
    if (
        isinstance(model, _OutputView)
        or text.training
        or model.training
        or text.args.tie_word_embeddings is not True
        or text.args.vocab_size != generator.vocab
        or getattr(weight, "shape", None) != (generator.vocab, text.args.hidden_size)
    ):
        raise ValueError("Expected an unmodified, tied evaluation decoder")
    head = Q8Embedding(model.embed_tokens)
    view = copy(generator)
    view._text = SimpleNamespace(
        args=text.args, model=_OutputView(model, head), make_cache=text.make_cache
    )
    return view, head.cost
