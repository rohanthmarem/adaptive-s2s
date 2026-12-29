from collections.abc import Mapping, Sequence
from weakref import ref

import numpy as np

from . import tone_attention_apple as _apple


require_precision = _apple.require_precision
STOPS = (248046, 248044)
_WIDTH = 1024
_INTERMEDIATE = 3584
_VOCAB = 248320
_BLOCKS = (22, 23)


def _snapshot(state):
    shapes = {
        f"branches.{i}.{key}": shape
        for i in _BLOCKS
        for key, shape in (("a", (4, _INTERMEDIATE)), ("b", (_WIDTH, 4)))
    }
    if not isinstance(state, Mapping) or set(state) != set(shapes):
        raise ValueError("Expected a single P41 arm with four projection tensors")
    result = {}
    for key, shape in shapes.items():
        value = state[key]
        if (
            not isinstance(value, np.ndarray)
            or np.ma.isMaskedArray(value)
            or value.shape != shape
            or value.dtype != np.float32
        ):
            raise ValueError(f"Expected FP32 {key} with shape {shape}")
        result[key] = np.array(value, order="C", copy=True)
        if not np.isfinite(result[key]).all():
            raise ValueError(f"Nonfinite P41 tensor {key}")
    return result


def _check_decoder(decoder, mx, linear):
    text = decoder.text
    model = decoder.backbone
    embedding = model.embed_tokens.weight
    if (
        model is not text.model
        or text.training
        or model.training
        or text.args.tie_word_embeddings is not True
        or text.args.hidden_size != _WIDTH
        or text.args.vocab_size != _VOCAB
        or embedding.shape != (_VOCAB, _WIDTH)
        or embedding.dtype != mx.float16
        or getattr(model, "pipeline_size", 1) != 1
        or len(model.layers) != 24
    ):
        raise ValueError("Expected the dense tied FP16 Qwen3.5-0.8B evaluation decoder")
    seen = {id(embedding)}
    for i in _BLOCKS:
        block = model.layers[i]
        mlp = getattr(block, "mlp", None)
        down = getattr(mlp, "down_proj", None)
        if (
            not isinstance(down, linear)
            or block.training
            or mlp.training
            or down.training
            or getattr(down, "bias", None) is not None
            or down.weight.shape != (_WIDTH, _INTERMEDIATE)
            or down.weight.dtype != mx.float16
            or id(down.weight) in seen
        ):
            raise ValueError(f"Expected an independent FP16 down projection at block {i}")
        seen.add(id(down.weight))


def _branch(mx, params, i):
    a, b = (mx.array(params[f"branches.{i}.{key}"]) for key in ("a", "b"))
    mx.eval(a, b)

    @mx.compile
    def add(hidden, base):
        delta = (hidden.astype(mx.float32) @ a.T) @ b.T
        return (base.astype(mx.float32) + delta).astype(base.dtype)

    return add


class _DownProjection:
    def __init__(self, turn, i, base, add):
        self._turn = ref(turn)
        self._block = i
        self._base = base
        self._add = add

    def __call__(self, hidden):
        turn = self._turn()
        if (
            turn is None
            or not turn._busy
            or turn._next >= len(_BLOCKS)
            or _BLOCKS[turn._next] != self._block
            or hidden.shape != (*turn._shape, _INTERMEDIATE)
            or hidden.dtype != turn._mx.float16
        ):
            raise RuntimeError("Unexpected P41 down projection activation")
        turn._check()
        turn._next += 1
        return self._add(hidden, self._base(hidden))


def _view(decoder, turn, branches):
    view = _apple._private_copy(decoder)
    view.backbone = _apple._private_copy(decoder.backbone)
    layers = list(decoder.backbone.layers)
    for i in _BLOCKS:
        block = _apple._private_copy(layers[i])
        mlp = _apple._private_copy(block.mlp)
        mlp.down_proj = _DownProjection(turn, i, mlp.down_proj, branches[i])
        block.mlp = mlp
        layers[i] = block
    view.backbone.layers = layers
    return view


class _Turn(_apple._Lease):
    def __init__(self, owner, current):
        self._current = current
        super().__init__(owner, None)

    def _check(self):
        require_precision()
        if self._current is not None and not self._current():
            raise RuntimeError("Stale P41 turn")
        super()._check()

    def advance(self, ids):
        branches = self._owner._branches
        if branches and not self._started:
            self._decoder = _view(self._decoder, self, branches)
        logits = super().advance(ids)
        if branches and self._next != len(_BLOCKS):
            raise RuntimeError("Expected both P41 projections on every decoder step")
        if logits.shape != (1, self.vocab) or logits.dtype != self._mx.float16:
            raise ValueError("Expected native last-position FP16 full-vocabulary logits")
        return logits


class ReversalGenerator:
    _current = None

    def __init__(self, decoder, state=None):
        params = None if state is None else _snapshot(state)
        require_precision()
        self._mx, linear = _apple._runtime()
        _check_decoder(decoder, self._mx, linear)
        self._decoder = decoder
        self._generation = object()
        self.vocab = _VOCAB
        self._branches = (
            {} if params is None else {i: _branch(self._mx, params, i) for i in _BLOCKS}
        )

    def invalidate(self):
        self._generation = object()

    def stream(self, prompt_ids, *, cap=192, current=None):
        from scripts import v6_tone_generate as greedy

        if current is not None and not callable(current):
            raise TypeError("Expected a callable turn ownership check")
        if (
            not isinstance(prompt_ids, (Sequence, np.ndarray))
            or getattr(prompt_ids, "ndim", 1) != 1
            or not 1 <= len(prompt_ids) <= 256
        ):
            raise ValueError("Expected one unpadded P41 prompt of at most 256 tokens")
        tail = ()
        if len(prompt_ids) > greedy.MAX_PROMPT:
            tail = greedy._tokens(prompt_ids[greedy.MAX_PROMPT:], self.vocab, prompt=True)
            prompt_ids = prompt_ids[:greedy.MAX_PROMPT]
        turn = _Turn(self, current)
        stream = greedy.TokenStream(turn, prompt_ids, None, STOPS, cap)
        stream._input.extend(tail)
        return stream
