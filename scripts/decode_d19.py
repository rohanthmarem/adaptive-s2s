from __future__ import annotations

from threading import current_thread
from time import perf_counter

from scripts import decode_d19_memory as memory

PREFIX = memory.PREFIX
PAGE = memory.PAGE
LAYERS = memory.LINEAR + memory.DENSE
AUDIO = (248070, 248076, 248071)
SLOTS = 8


def system_prefix(render, system, end_id):
    tokens = render(system_prompt=system, history=[], user_text=".", num_audio_tokens=SLOTS)
    if end_id not in tokens or tokens.index(end_id) < PREFIX or set(AUDIO).intersection(tokens[:PREFIX]):
        raise ValueError("No complete static system block")
    return tuple(tokens[:PREFIX])


def eligible(prefix, tokens, limit):
    if (
        len(prefix) != PREFIX or tuple(tokens[:PREFIX]) != prefix
        or not memory.CONTEXTS[0] <= len(tokens) <= memory.CONTEXTS[-1]
        or type(limit) is not int or not 1 <= limit <= 96
        or len(tokens) + limit - 1 > PAGE or set(AUDIO).intersection(prefix)
    ):
        return False
    start, pad, end = AUDIO
    if tokens.count(start) != 1 or tokens.count(end) != 1 or tokens.count(pad) != SLOTS:
        return False
    first = tokens.index(start) + 1
    return list(tokens[first:first + SLOTS + 1]) == [pad] * SLOTS + [end]


def linear(index):
    return (index + 1) % 4 != 0


def layout(cache):
    if len(cache) != LAYERS or len({id(layer) for layer in cache}) != LAYERS:
        raise ValueError("Expected independent dense 0.8B cache containers")
    for i, layer in enumerate(cache):
        if linear(i):
            if layer.lengths is not None or layer.left_padding is not None:
                raise ValueError("Padded recurrent cache")
        elif layer.step != PAGE:
            raise ValueError("Unexpected attention allocation unit")


def tail(mx, value, indices):
    if value.shape != (1, memory.TAIL, memory.CHANNELS) or value.dtype != mx.float16:
        raise ValueError("Unexpected convolution history")
    return mx.take(value, indices, axis=1)


def compact(mx, cache):
    indices = mx.arange(memory.TAIL)
    kept = []
    for i, layer in enumerate(cache):
        if linear(i):
            layer[0] = tail(mx, layer[0], indices)
            kept.append(layer[0])
    if len(kept) != memory.LINEAR:
        raise ValueError("Partial convolution history")
    return kept


def capture(mx, cache):
    layout(cache)
    tail_indices = mx.arange(memory.TAIL)
    positions = mx.arange(PREFIX)
    snapshot = []
    for i, layer in enumerate(cache):
        if linear(i):
            state = layer[1]
            if state.shape != (1, 16, 128, 128) or state.dtype != mx.float32:
                raise ValueError("Unexpected recurrent checkpoint")
            snapshot.append((tail(mx, layer[0], tail_indices), state))
        else:
            pair = layer.keys, layer.values
            if layer.offset != PREFIX or any(
                array.shape != (1, 2, PAGE, 256) or array.dtype != mx.float16 for array in pair
            ):
                raise ValueError("Unexpected attention checkpoint")
            snapshot.append(tuple(mx.take(array, positions, axis=2) for array in pair))
    return tuple(snapshot)


def resume(snapshot, fresh):
    layout(fresh)
    if len(snapshot) != LAYERS:
        raise ValueError("Partial checkpoint")
    for i, pair in enumerate(snapshot):
        expected = (
            ((1, memory.TAIL, memory.CHANNELS), (1, 16, 128, 128)) if linear(i)
            else ((1, 2, PREFIX, 256),) * 2
        )
        if tuple(array.shape for array in pair) != expected:
            raise ValueError("Misaligned checkpoint")
    for i, layer in enumerate(fresh):
        if linear(i):
            if layer[0] is not None or layer[1] is not None:
                raise ValueError("Prior recurrent state")
        elif layer.offset != 0 or layer.keys is not None or layer.values is not None:
            raise ValueError("Prior attention state")
    for i, (layer, pair) in enumerate(zip(fresh, snapshot, strict=True)):
        if linear(i):
            layer[0], layer[1] = pair
        else:
            layer.keys, layer.values = pair
            layer.offset = PREFIX
            layer.step = PAGE - PREFIX


def build(mx, decoder, prefix):
    cache = decoder.text.make_cache()
    ids = mx.array([list(prefix)], dtype=mx.int32)
    decoder.backbone(ids, cache=cache)
    snapshot = capture(mx, cache)
    del cache
    mx.eval(*(value for pair in snapshot for value in pair))
    return snapshot


def native_trial(decoder, weights, render, vocab, arm, allocation_rows, runtime_pin, **observers):
    memory.qualify(allocation_rows)
    if memory.release() != runtime_pin:
        raise ValueError("The allocation receipt belongs to another runtime")
    import mlx.core as mx

    from inkling_duplex.affect_tokens import AFFECTS, SLOTS as native_slots
    from inkling_duplex.apple_generation import AppleDecoder, greedy_ids
    from scripts import v6_native_code_live as native
    from scripts.v6_reply import SYSTEM

    if (
        type(decoder) is not AppleDecoder or type(weights) is not native.Weights
        or weights.name not in native.NATIVE or type(weights.bridge) is not native.Table
        or decoder.vocab != 248320 or len(decoder.backbone.layers) != LAYERS
        or native_slots != SLOTS or len(AFFECTS) != 5
        or tuple(weights.bridge.codes.codes.shape) != (len(AFFECTS), SLOTS, memory.WIDTH)
        or any(layer.training or layer.is_linear != linear(i)
               for i, layer in enumerate(decoder.backbone.layers))
        or mx.default_device() != mx.gpu or not mx.metal.is_available()
    ):
        raise ValueError("Expected a frozen native 0.8B decoder")
    prefix = system_prefix(render, SYSTEM, vocab.convert_tokens_to_ids("<|im_end|>"))
    return NativeTrial(decoder, prefix, arm, allocation_rows, mx=mx, greedy=greedy_ids,
                       bridge=weights.bridge, **observers)


class NativeTrial:
    def __init__(self, decoder, prefix, arm, allocation_rows, *, mx, greedy, observe=None, witness=None, bridge=None):
        memory.qualify(allocation_rows)
        if arm not in ("compact", "split", "reuse") or decoder.width != memory.WIDTH:
            raise ValueError("Unregistered decoder")
        if len(prefix) != PREFIX or set(AUDIO).intersection(prefix):
            raise ValueError("Nonstatic prefix")
        self._decoder = decoder
        self._owner = current_thread()
        self._bridge = bridge
        self._prefix = tuple(prefix)
        self._arm = arm
        self._snapshot = None
        self._mx = mx
        self._greedy = greedy
        self._observe = observe
        self._witness = witness
        self._busy = False
        self.hits = self.builds = self.bypasses = 0

    def close(self):
        if self._busy or self._owner is not current_thread():
            raise RuntimeError("Decoder ownership")
        self._snapshot = None
        self._decoder = None
        self._bridge = self._observe = self._witness = None

    def generate(self, prompt, pad, stops, limit, **features):
        start = perf_counter()
        if self._decoder is None or self._busy or self._owner is not current_thread():
            raise RuntimeError("Decoder ownership")
        self._busy = True
        try:
            if (
                self._bridge is not None and features.get("bridge") is not self._bridge
                or prompt.ndim != 2 or prompt.shape[0] != 1
                or not eligible(self._prefix, prompt[0].tolist(), limit)
            ):
                self._snapshot = None
                self.bypasses += 1
                decoder = self._decoder
                if self._observe is not None:
                    from scripts.decode_d19_audit import Reference

                    decoder = Reference(decoder, self._observe)
                overhead = perf_counter() - start
                tokens, first, total = decoder.generate(prompt, pad, stops, limit, **features)
                return tokens, first + overhead, total + overhead
            return self._run(start, prompt, pad, stops, limit, features)
        except BaseException:
            self._snapshot = None
            raise
        finally:
            self._busy = False

    def _run(self, start, prompt, pad, stops, limit, features):
        mx = self._mx
        decoder = self._decoder
        ids, embeddings = decoder.prefix(prompt, pad, **features)
        if (
            embeddings is None or embeddings.shape != (1, prompt.shape[1], memory.WIDTH)
            or embeddings.dtype != mx.float16
        ):
            raise ValueError("Expected native FP16 conditioning")
        cache = decoder.text.make_cache()
        if self._arm == "compact":
            layout(cache)
        else:
            if self._snapshot is None:
                self._snapshot = build(mx, decoder, self._prefix)
                self.builds += 1
            else:
                self.hits += 1
            if self._witness is not None:
                self._witness(self._snapshot)
            resume(self._snapshot, cache)
            if self._arm == "split":
                self._snapshot = None
            ids, embeddings = ids[:, PREFIX:], embeddings[:, PREFIX:]
        setup = perf_counter() - start

        def step(last):
            if last is None:
                logits = decoder.advance(ids, cache, embeddings)
                kept = compact(mx, cache)
            else:
                logits = decoder.advance(mx.array([[last]], dtype=mx.int32), cache)
                kept = ()
            choice = mx.argmax(logits, axis=-1)
            valid = mx.all(mx.isfinite(logits))
            mx.eval(choice, valid, *kept)
            if not valid.item():
                raise FloatingPointError("Non-finite generation logits")
            if self._observe is not None:
                self._observe(last, logits, cache)
            return choice.item()

        tokens, first, total = self._greedy(step, stops, limit)
        if self._witness is not None and self._snapshot is not None:
            self._witness(self._snapshot)
        return tokens, first + setup, total + setup
