import os
import sys
import weakref
from collections.abc import Mapping
from contextlib import AbstractContextManager
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

import numpy as np


_INITIAL_PRECISION = os.environ.get("MLX_ENABLE_TF32")
_LAYERS = (19, 23)
_SITES = tuple((i, name) for i in _LAYERS for name in ("v_proj", "o_proj"))
_MODES = ("context", "shared", "final_only", "disabled")


@lru_cache(maxsize=1)
def _runtime():
    if any(name in sys.modules for name in ("mlx.core", "mlx.nn", "mlx_lm")):
        raise RuntimeError("Call require_precision() before importing MLX in a fresh process")
    import mlx.core as mx
    from mlx.nn import Linear

    return mx, Linear


def require_precision():
    if _INITIAL_PRECISION != "0" or os.environ.get("MLX_ENABLE_TF32") != "0":
        raise RuntimeError("Launch a fresh process with MLX_ENABLE_TF32=0")
    mx, _ = _runtime()
    if sys.modules.get("mlx.core") is not mx:
        raise RuntimeError("MLX runtime changed since the precision check")


@dataclass(frozen=True, slots=True)
class Layout:
    width: int = 1024
    value: int = 512
    attention: int = 2048
    vocab: int = 248320

    def __post_init__(self):
        sizes = self.width, self.value, self.attention, self.vocab
        if any(type(n) is not int or n < 1 for n in sizes) or self.attention % self.value:
            raise ValueError("Invalid attention dimensions")

    def shapes(self):
        return {"v_proj": (self.value, self.width), "o_proj": (self.width, self.attention)}


def _snapshot(state, layout):
    shapes = {}
    for i in _LAYERS:
        for name, (out_size, in_size) in layout.shapes().items():
            prefix = f"projections.{i}_{name}."
            shapes[prefix + "A"] = (4, in_size)
            shapes[prefix + "B"] = (out_size, 4)
            shapes[prefix + "G"] = (4, 4)
    if not isinstance(state, Mapping) or set(state) != set(shapes):
        raise ValueError("Expected the twelve P40 projection tensors")
    snapshot = {}
    for key, shape in shapes.items():
        array = state[key]
        if (
            not isinstance(array, np.ndarray)
            or np.ma.isMaskedArray(array)
            or array.shape != shape
            or array.dtype != np.float32
            or not np.isfinite(array).all()
        ):
            raise ValueError(f"Expected finite FP32 {key} with shape {shape}")
        snapshot[key] = array.copy(order="C")
    return snapshot


def _check_decoder(decoder, layout, mx, linear):
    text = decoder.text
    model = decoder.backbone
    embedding = model.embed_tokens.weight
    if (
        model is not text.model
        or text.training
        or model.training
        or text.args.tie_word_embeddings is not True
        or text.args.hidden_size != layout.width
        or text.args.vocab_size != layout.vocab
        or embedding.shape != (layout.vocab, layout.width)
        or embedding.dtype != mx.float16
        or getattr(model, "pipeline_size", 1) != 1
        or len(model.layers) != 24
    ):
        raise ValueError("Expected the dense tied FP16 Qwen3.5 text decoder in evaluation mode")
    for i in _LAYERS:
        block = model.layers[i]
        if block.is_linear or block.training or block.self_attn.training:
            raise ValueError(f"Expected full attention at layer {i}")
        for name, shape in layout.shapes().items():
            base = getattr(block.self_attn, name)
            if (
                not isinstance(base, linear)
                or base.training
                or getattr(base, "bias", None) is not None
                or base.weight.dtype != mx.float16
                or base.weight.shape != shape
            ):
                raise ValueError(f"Unexpected base projection at {i}.{name}")


def _weights(mx, state, key):
    a, b, g = (mx.array(state[key + suffix]) for suffix in ("A", "B", "G"))
    gain = 1 + (g - mx.mean(g, axis=0))
    if not mx.all(mx.isfinite(gain)).item():
        raise ValueError("Nonfinite centered P40 gain")
    mx.eval(a, b, gain)

    @mx.compile
    def add(hidden, base, modulation):
        low = hidden.astype(mx.float32) @ a.T
        delta = (low * modulation) @ b.T
        return (base.astype(mx.float32) + delta).astype(base.dtype)

    return add, gain


class _Projection:
    def __init__(self, lease, original, site, weights, code, mode):
        self._lease = weakref.ref(lease)
        self._base = original
        self._site = site
        self._add, gains = weights
        self._mx = lease._mx
        self._final_only = mode == "final_only"
        self._gain = (
            self._mx.ones((1, 4), dtype=self._mx.float32)
            if mode == "shared"
            else gains[code : code + 1]
        )

    def __call__(self, hidden):
        lease = self._lease()
        if lease is None or not lease._busy:
            raise RuntimeError("Inactive attention projection")
        lease._check()
        if (
            lease._next >= len(_SITES)
            or _SITES[lease._next] != self._site
            or hidden.shape != (*lease._shape, self._base.weight.shape[1])
            or hidden.dtype != self._mx.float16
        ):
            raise RuntimeError("Unexpected attention activation")
        lease._next += 1
        base = self._base(hidden)
        lease._check()
        gain = self._gain
        if self._final_only and hidden.shape[1] > 1:
            shared = self._mx.ones((hidden.shape[1] - 1, 4), dtype=self._mx.float32)
            gain = self._mx.concatenate((shared, gain), axis=0)
        return self._add(hidden, base, gain)


def _private_copy(module):
    view = copy(module)
    if view is module:
        raise ValueError("Attention views require independent module containers")
    return view


def _view(decoder, lease, weights, code, mode):
    view = _private_copy(decoder)
    view.backbone = _private_copy(decoder.backbone)
    layers = list(decoder.backbone.layers)
    for i in _LAYERS:
        block = _private_copy(layers[i])
        attention = _private_copy(block.self_attn)
        for name in ("v_proj", "o_proj"):
            original = getattr(attention, name)
            projection = _Projection(lease, original, (i, name), weights[i, name], code, mode)
            setattr(attention, name, projection)
        block.self_attn = attention
        layers[i] = block
    view.backbone.layers = layers
    return view


class _Lease(AbstractContextManager):
    _head = None

    def __init__(self, owner, tone):
        if tone is not None and (
            not isinstance(tone, Integral) or isinstance(tone, bool) or not 0 <= tone < 4
        ):
            raise ValueError("Expected one of the four tone codes or None")
        self._owner = owner
        self._generation = owner._generation
        self._mx = owner._mx
        self._text = owner._decoder.text
        self.vocab = owner.vocab
        self._code = None if tone is None or owner._mode == "disabled" else int(tone)
        self._cache = None
        self._busy = self._started = self._closed = False
        self._check()
        self._decoder = owner._decoder

    def _check(self):
        if (
            self._closed
            or (self._cache is not None and len(self._cache) != 24)
            or self._generation is not self._owner._generation
            or (self._owner._current is not None and not self._owner._current())
        ):
            raise RuntimeError("Stale attention lease")

    def close(self):
        self._closed = True
        if self._cache is not None:
            self._cache.clear()
        self._cache = self._decoder = None

    def __exit__(self, *exc):
        self.close()

    def advance(self, ids, embeddings=None):
        if self._busy:
            raise RuntimeError("Recursive attention lease activation")
        self._busy = True
        try:
            self._check()
            if (
                ids.ndim != 2
                or ids.shape[0] != 1
                or ids.dtype != self._mx.int32
                or not ids.shape[1]
                or (self._started and (ids.shape[1] != 1 or embeddings is not None))
                or (
                    embeddings is not None
                    and (
                        embeddings.shape != (*ids.shape, self._text.args.hidden_size)
                        or embeddings.dtype != self._mx.float16
                    )
                )
            ):
                raise ValueError("Expected one prompt followed by single int32 decode tokens")
            if self._code is not None and not self._started:
                self._decoder = _view(
                    self._decoder, self, self._owner._weights, self._code, self._owner._mode
                )
            if self._cache is None:
                self._cache = self._text.make_cache()
            self._shape = ids.shape
            self._next = 0
            self._check()
            logits = self._decoder.advance(ids, self._cache, embeddings)
            self._check()
            if self._code is not None and self._next != len(_SITES):
                raise RuntimeError("Expected all four P40 projections to run")
            self._started = True
            return logits
        except BaseException:
            self.close()
            raise
        finally:
            self._busy = False

    def _decision(self, tokens, cache, tone):
        if tone is not None or (self._cache is not None and self._cache is not cache):
            self.close()
            raise RuntimeError("Changed cue or cache within a stream")
        self._cache = cache
        mx = self._mx
        logits = self.advance(mx.array([tokens], dtype=mx.int32))
        choice = mx.argmax(logits, axis=-1)
        valid = mx.all(mx.isfinite(logits))
        mx.eval(choice, valid)
        self._check()
        if not valid.item():
            raise FloatingPointError("Nonfinite generation logits")
        return int(choice.item())


class AttentionGenerator:
    def __init__(self, decoder, state=None, *, mode="context", current=None, layout=Layout()):
        if (
            mode not in _MODES
            or not isinstance(layout, Layout)
            or (current is not None and not callable(current))
        ):
            raise ValueError("Invalid attention mode, layout or lease guard")
        params = None if state is None and mode == "disabled" else _snapshot(state, layout)
        require_precision()
        mx, linear = _runtime()
        _check_decoder(decoder, layout, mx, linear)
        self._decoder = decoder
        self._mx = mx
        self._generation = object()
        self._mode = mode
        self._current = current
        self.vocab = layout.vocab
        self._weights = {}
        if mode != "disabled":
            self._weights = {
                (i, name): _weights(mx, params, f"projections.{i}_{name}.")
                for i, name in _SITES
            }

    def invalidate(self):
        self._generation = object()

    def lease(self, tone):
        return _Lease(self, tone)

    def stream(self, prompt_ids, tone, stops, cap):
        from scripts.v6_tone_generate import TokenStream

        return TokenStream(self.lease(tone), prompt_ids, None, stops, cap)
