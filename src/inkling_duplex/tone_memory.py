from __future__ import annotations

import math
from collections import deque
from contextlib import contextmanager
from dataclasses import InitVar, dataclass, field
from weakref import ref

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


TICK = 1280
GATED_VIEWS = ("small", "wide_delta", "wf4", "wf8", "wf16")
VIEW_WIDTH = 192
HEADS = 4
HEAD_WIDTH = 8
_FLOATS = (torch.float16, torch.bfloat16, torch.float32)


def _view_count(n):
    if type(n) is not int or not 1 <= n <= len(GATED_VIEWS):
        raise ValueError("Expected one to five ordered projections per tick")
    return n


def _clock(values, batch, device):
    if (
        not isinstance(values, torch.Tensor)
        or values.dtype != torch.long
        or values.shape != (batch,)
        or values.device != device
    ):
        raise ValueError("Expected one aligned int64 index per row")


def _trainable_input(tensor):
    if torch.is_grad_enabled() and tensor.is_inference():
        return tensor.clone()
    return tensor


def cutoff_batch(frames, samples, *, lengths=None):
    if (
        not isinstance(frames, torch.Tensor)
        or frames.ndim != 4
        or not len(frames)
        or frames.shape[-1] != VIEW_WIDTH
        or frames.dtype not in _FLOATS
    ):
        raise ValueError("Expected [batch, complete ticks, views, 192] projections")
    batch, steps, views, width = frames.shape
    _view_count(views)
    _clock(samples, batch, frames.device)
    count = samples // TICK
    limit = torch.full_like(count, steps) if lengths is None else lengths
    _clock(limit, batch, frames.device)
    if ((count < 0) | (count > limit) | (limit > steps)).any():
        raise ValueError("Cutoff exceeds available complete ticks or padded length")
    valid = count > 0
    if not steps:
        return frames.new_zeros((batch, views, width)), valid
    rows = valid.nonzero(as_tuple=True)[0]
    selected = frames.new_zeros((batch, views, width))
    selected[rows] = frames[rows, count[rows] - 1]
    if not torch.isfinite(selected).all():
        raise ValueError("Nonfinite projection at cutoff")
    return selected, valid


@dataclass(frozen=True, slots=True)
class ToneCutoff:
    memory: InitVar[ToneMemory]
    sample: int
    end_sample: int = field(init=False)
    _memory: ref = field(init=False, repr=False)
    _epoch: object = field(init=False, repr=False)
    _data: bytes | None = field(init=False, repr=False)

    def __post_init__(self, memory):
        if not isinstance(memory, ToneMemory) or type(self.sample) is not int or self.sample < 0:
            raise ValueError("Expected a nonnegative turn-relative sample cutoff")
        end = self.sample // TICK * TICK
        object.__setattr__(self, "_memory", ref(memory))
        object.__setattr__(self, "_epoch", memory._require_current())
        object.__setattr__(self, "end_sample", end)
        object.__setattr__(self, "_data", memory._lookup(end))

    @property
    def views(self):
        memory = self._memory()
        if memory is None or memory._require_current() is not self._epoch:
            raise RuntimeError("Stale acoustic cutoff")
        if self._data is None:
            return None
        return np.frombuffer(self._data, dtype=np.float32).reshape(-1, VIEW_WIDTH)


class ToneMemory:
    def __init__(self, turn=None, *, views=5):
        self._views = _view_count(views)
        self._frames = deque(maxlen=5)
        self.reset(turn)

    def reset(self, turn=None):
        self.cancel()
        if turn is not None:
            turn.session.require_current(turn)
            reader = turn.model.reader
            if (
                self._views != len(GATED_VIEWS)
                or getattr(reader, "keys", None) != GATED_VIEWS
                or getattr(reader, "rank", None) != VIEW_WIDTH
            ):
                raise ValueError("Expected the ordered five-view gated listener")
        self._turn = turn
        self._epoch = object()

    def cancel(self):
        self._frames.clear()
        self._turn = self._epoch = None

    def _require_current(self):
        if self._epoch is None:
            raise RuntimeError("Cancelled tone memory")
        if self._turn is not None:
            self._turn.session.require_current(self._turn)
        return self._epoch

    def _lookup(self, end_sample):
        if not end_sample:
            return None
        for stamp, data in reversed(self._frames):
            if end_sample == stamp:
                return data
        raise ValueError("No retained projection at the requested complete tick")

    def cutoff(self, sample):
        return ToneCutoff(self, sample)

    def _record(self, values, end_sample):
        if (
            not isinstance(values, np.ndarray)
            or values.shape != (self._views, VIEW_WIDTH)
            or values.dtype != np.float32
            or not np.isfinite(values).all()
        ):
            raise ValueError("Expected finite float32 projections [views, 192]")
        self._frames.append((end_sample, values.tobytes()))

    def push(self, views, end_sample):
        self._require_current()
        if self._turn is not None:
            raise RuntimeError("Use capture for a bound listener")
        last = self._frames[-1][0] if self._frames else 0
        if type(end_sample) is not int or end_sample != last + TICK:
            raise ValueError("Expected the next complete 1280-sample tick")
        if isinstance(views, torch.Tensor):
            if views.dtype not in _FLOATS or views.device.type != "cpu":
                raise ValueError("Live projections require a floating-point CPU tensor")
            views = views.detach().float().numpy()
        self._record(views, end_sample)

    def capture(self):
        self._require_current()
        if self._turn is None:
            raise RuntimeError("No bound listener")
        end = len(self._turn.cues) * TICK
        if not end or (self._frames and end <= self._frames[-1][0]):
            raise ValueError("Expected a new complete listener tick")
        vector = self._turn.vector()
        if not isinstance(vector, np.ndarray) or vector.shape != (self._views * VIEW_WIDTH,):
            raise ValueError("Unexpected gated projection width")
        if len(self._turn.cues) * TICK != end:
            raise RuntimeError("Listener advanced during capture")
        self._record(vector.reshape(self._views, VIEW_WIDTH), end)


class ToneAdapter(nn.Module):
    def __init__(self, width, *, views=5, seed=0):
        super().__init__()
        if type(width) is not int or width <= 0 or type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("Expected a positive hidden width and unsigned seed")
        self.width = width
        self.views = _view_count(views)
        rank = HEADS * HEAD_WIDTH
        rng = torch.Generator(device="cpu").manual_seed(seed)
        options = {"dtype": torch.float32, "device": "cpu"}

        def weights(rows, cols):
            return nn.Parameter(torch.randn(rows, cols, generator=rng, **options) / math.sqrt(cols))

        self.query = weights(rank, width)
        self.key_value = weights(2 * rank, self.views * VIEW_WIDTH)
        self.out = nn.Parameter(torch.zeros(width, rank, **options))

    def forward(self, hidden, audio=None, valid=None, *, enabled=True):
        if (
            type(enabled) is not bool
            or not isinstance(hidden, torch.Tensor)
            or hidden.ndim != 2
            or not len(hidden)
            or hidden.shape[1] != self.width
            or hidden.dtype not in _FLOATS
            or any(p.dtype != torch.float32 or p.device != hidden.device for p in self.parameters())
        ):
            raise ValueError("Expected [batch, width] states and colocated FP32 parameters")
        if isinstance(audio, ToneCutoff):
            if len(hidden) != 1 or valid is not None:
                raise ValueError("A live cutoff owns its validity and covers exactly one row")
            values = audio.views
            if values is None:
                return hidden
            if values.shape != (self.views, VIEW_WIDTH):
                raise ValueError("Cutoff and adapter must have the same projection count")
            if not enabled:
                return hidden
            audio = torch.from_numpy(values.copy())[None].to(hidden.device)
        if valid is not None and (
            not isinstance(valid, torch.Tensor)
            or valid.shape != (len(hidden),)
            or valid.dtype != torch.bool
            or valid.device != hidden.device
        ):
            raise ValueError("Expected a boolean availability mask per row")
        if audio is None:
            if valid is not None and valid.any():
                raise ValueError("Missing projections marked available")
            return hidden
        if (
            not isinstance(audio, torch.Tensor)
            or audio.shape != (len(hidden), self.views, VIEW_WIDTH)
            or audio.dtype not in _FLOATS
            or audio.device != hidden.device
        ):
            raise ValueError("Expected aligned [batch, views, 192] projections")
        if not enabled:
            return hidden
        with torch.autocast(hidden.device.type, enabled=False):
            if valid is not None:
                valid = _trainable_input(valid)
                audio = audio.masked_fill(~valid[:, None, None], 0)
            x = hidden.float()
            normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
            q = F.linear(normalized, self.query).view(-1, HEADS, HEAD_WIDTH)
            kv = F.linear(_trainable_input(audio.float()).flatten(1), self.key_value)
            k, v = kv.view(-1, 2, HEADS, HEAD_WIDTH).unbind(1)
            scores = (q * k).sum(-1, keepdim=True) / math.sqrt(HEAD_WIDTH)
            tone = scores.sigmoid() * q * v
            result = (x + F.linear(tone.flatten(1), self.out)).to(hidden.dtype)
            if not torch.isfinite(result).all():
                raise ValueError("Nonfinite tone adapter output")
            return result if valid is None else torch.where(valid[:, None], result, hidden)

    @contextmanager
    def prefill(self, norm, audio=None, valid=None, *, positions=None, enabled=True):
        if not isinstance(norm, nn.Module) or norm._forward_pre_hooks:
            raise ValueError("Expected an unbound final normalization module")
        called = False

        def inject(module, args, kwargs):
            nonlocal called
            if called:
                raise RuntimeError("Expected only one prefill through the final norm")
            called = True
            if len(args) == 1 and not kwargs:
                sequence = args[0]
            elif not args and len(kwargs) == 1 and set(kwargs) <= {"x", "hidden_states"}:
                sequence = next(iter(kwargs.values()))
            else:
                raise ValueError("Unexpected final norm arguments")
            if (
                not isinstance(sequence, torch.Tensor)
                or sequence.ndim != 3
                or not sequence.shape[1]
            ):
                raise ValueError("Expected [batch, time, width] prefill states")
            if positions is None:
                index = (slice(None), -1)
            else:
                _clock(positions, len(sequence), sequence.device)
                if ((positions < 0) | (positions >= sequence.shape[1])).any():
                    raise ValueError("Invalid final prompt positions")
                index = (
                    torch.arange(len(sequence), device=sequence.device),
                    _trainable_input(positions),
                )
            states = sequence[index]
            updated = self(states, audio, valid, enabled=enabled)
            if updated is states:
                return None
            result = sequence.clone()
            result[index] = updated
            if args:
                return (result,), kwargs
            return args, {next(iter(kwargs)): result}

        with norm.register_forward_pre_hook(inject, with_kwargs=True):
            yield
        if not called:
            raise RuntimeError("Prefill did not reach the final norm")
