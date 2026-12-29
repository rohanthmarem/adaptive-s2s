from collections.abc import Iterator, Sequence, Set
from contextlib import AbstractContextManager
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from time import perf_counter_ns
from typing import Literal


MAX_PROMPT = 224
MAX_TOKENS = 192
PAD_AND_AUDIO = frozenset((248044, 248070, 248076, 248071))


@dataclass(frozen=True, slots=True)
class TokenEvent:
    token_id: int
    index: int
    is_stop: bool
    finish_reason: Literal["stop", "length"] | None
    step_s: float
    elapsed_s: float
    active_s: float
    setup_s: float


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def _tokens(values, vocab, *, prompt):
    import numpy as np

    accepted = (Sequence, np.ndarray) if prompt else (Sequence, np.ndarray, Set)
    if (
        not isinstance(values, accepted)
        or isinstance(values, (str, bytes, bytearray))
        or np.ma.isMaskedArray(values)
        or getattr(values, "ndim", 1) != 1
        or not 1 <= len(values) <= (MAX_PROMPT if prompt else vocab)
    ):
        raise ValueError("Expected a nonempty token vector within the length bound")
    tokens = []
    for value in values:
        if not _integer(value) or not 0 <= int(value) < vocab:
            raise ValueError("Expected in-vocabulary integer IDs")
        tokens.append(int(value))
    if prompt and PAD_AND_AUDIO.intersection(tokens):
        raise ValueError("Expected an unpadded text prompt without audio markers")
    return tokens


def _prepare(head, tone):
    if tone is None:
        return None
    if head is None:
        raise ValueError("A tone requires a contextual checkpoint and support")
    if _integer(tone):
        return head.prepare([int(tone)])

    import numpy as np

    weights = np.asarray(tone)
    if (
        np.ma.isMaskedArray(tone)
        or weights.shape != (4,)
        or weights.dtype.kind not in "fiu"
        or any(isinstance(v, (bool, np.bool_)) for v in tone)
    ):
        raise ValueError("Expected a tone code or four mixture probabilities")
    return head.prepare(weights.astype(np.float64, copy=False)[None, :])


class TokenStream(Iterator[TokenEvent], AbstractContextManager):
    def __init__(self, generator, prompt_ids, tone, stops, cap):
        self._start = perf_counter_ns()
        if not _integer(cap) or not 1 <= cap <= MAX_TOKENS:
            raise ValueError(f"Expected a generation cap between 1 and {MAX_TOKENS}")
        self._cap = int(cap)
        self._index = 0
        self._generator = generator
        self._input = _tokens(prompt_ids, generator.vocab, prompt=True)
        self._stops = frozenset(_tokens(stops, generator.vocab, prompt=False))
        self._tone = _prepare(generator._head, tone)
        self._cache = generator._text.make_cache()
        if not self._cache:
            raise ValueError("Expected a fresh incremental decoder cache")
        self._active = self._setup = perf_counter_ns() - self._start

    @property
    def closed(self):
        return self._cache is None

    def close(self):
        if not self.closed:
            self._cache.clear()
            self._cache = self._input = self._tone = self._generator = self._stops = None

    def __exit__(self, *exc):
        self.close()

    def __next__(self):
        if self.closed:
            raise StopIteration
        begin = perf_counter_ns()
        try:
            token = self._generator._decision(self._input, self._cache, self._tone)
            index = self._index
            self._index += 1
            stopped = token in self._stops
            reason = "stop" if stopped else "length" if self._index == self._cap else None
            if reason is None:
                self._input = [token]
            else:
                self.close()
            end = perf_counter_ns()
            self._active += end - begin
            return TokenEvent(
                token_id=token,
                index=index,
                is_stop=stopped,
                finish_reason=reason,
                step_s=(end - begin) / 1e9,
                elapsed_s=(end - self._start) / 1e9,
                active_s=self._active / 1e9,
                setup_s=self._setup / 1e9,
            )
        except BaseException:
            self.close()
            raise


class ToneGenerator:
    def __init__(self, decoder, state=None, support=None):
        if (state is None) != (support is None):
            raise ValueError("Supply both contextual readout parameters and support or neither")

        import mlx.core as mx
        from inkling_duplex.tone_mlx import Layout, ToneMLX

        text = decoder.text
        layout = Layout()
        embedding = text.model.embed_tokens
        if (
            text.args.tie_word_embeddings is not True
            or text.training
            or text.model.training
            or text.args.hidden_size != layout.width
            or text.args.vocab_size != layout.vocab
            or embedding.weight.shape != (layout.vocab, layout.width)
            or embedding.weight.dtype != mx.float16
        ):
            raise ValueError("Expected the dense tied FP16 Qwen3.5-0.8B evaluation decoder")
        self.vocab = layout.vocab
        self._mx = mx
        self._text = text
        self._head = None if state is None else ToneMLX(state, support)

    @classmethod
    def load(cls, folder, weights, state=None, support=None):
        from inkling_duplex.apple_generation import AppleDecoder

        return cls(AppleDecoder.load(Path(folder), weights), state, support)

    def stream(self, prompt_ids, tone, stops, cap):
        return TokenStream(self, prompt_ids, tone, stops, cap)

    def _decision(self, tokens, cache, tone):
        mx = self._mx
        ids = mx.array([tokens], dtype=mx.int32)
        hidden = self._text.model(ids, cache=cache)[:, -1, :]
        logits = self._text.model.embed_tokens.as_linear(hidden)
        if tone is not None:
            logits = self._head(hidden, logits, tone)
        choice = mx.argmax(logits, axis=-1)
        valid = mx.all(mx.isfinite(logits))
        mx.eval(choice, valid)
        if not valid.item():
            raise FloatingPointError("Nonfinite greedy logits")
        return int(choice.item())
