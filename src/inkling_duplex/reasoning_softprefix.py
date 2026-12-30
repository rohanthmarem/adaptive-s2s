from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .acoustic_generation import greedy_tokens


START, AUDIO, END = 248070, 248076, 248071
PAD, STOP = 248044, 248046
SAMPLES, STRIDE, WIDTH = 1280, 4, 960
VIEWS = ("small", "wide_delta", "wf4", "wf8", "wf16")
PLAN_SHA = "881de86f2476e686a3711ddc6c208e392117c162b99f0949d3538116fa04a47c"


class Slots(NamedTuple):
    values: Tensor
    valid: Tensor

    def size(self, dim: int) -> int:
        return self.values.size(dim)

    def to(self, device) -> Slots:
        return Slots(self.values.to(device), self.valid.to(device))

    def take(self, indices: Tensor) -> Slots:
        return Slots(self.values[indices], self.valid[indices])

    def counts(self) -> Tensor:
        mask = self.valid
        if (
            self.values.ndim != 3 or self.values.dtype != torch.float32
            or self.values.shape[-1] != WIDTH + 4 or not self.values.numel()
            or mask.dtype != torch.bool or mask.device != self.values.device
            or mask.shape != self.values.shape[:2] or not mask[:, 0].all()
            or (mask[:, 1:] & ~mask[:, :-1]).any()
            or not torch.isfinite(self.values[mask]).all()
        ):
            raise ValueError("Expected a nonempty valid prefix of finite float32 speech slots")
        return mask.sum(1)


def pack(ticks: Tensor, lengths: Tensor, rms: Tensor, evidence: Tensor, *, offset: int = 0) -> Slots:
    if (
        ticks.ndim != 3 or ticks.dtype != torch.float32 or not ticks.numel()
        or ticks.shape[-1] not in (8, 384, WIDTH)
        or lengths.shape != (len(ticks),) or lengths.dtype not in (torch.int32, torch.int64)
        or type(offset) is not int or offset < 0 or offset % STRIDE
        or any(x.device != ticks.device for x in (lengths, rms, evidence))
        or any(x.dtype != torch.float32 or x.shape != ticks.shape[:2] for x in (rms, evidence))
        or (lengths < 1).any() or (lengths > ticks.shape[1]).any()
    ):
        raise ValueError("Each row needs complete aligned 80 ms ticks and a valid length")
    batch, size, width = ticks.shape
    valid = torch.arange(size, device=ticks.device)[None] < lengths[:, None]
    data = torch.cat((ticks, rms[..., None], evidence[..., None]), dim=-1)
    data = data.masked_fill(~valid[..., None], 0)
    if not torch.isfinite(data).all() or (rms[valid] < 0).any():
        raise ValueError("Invalid active speech tick")
    pad = -size % STRIDE
    count = F.pad(valid, (0, pad)).reshape(batch, -1, STRIDE).sum(2)
    groups = F.pad(data, (0, 0, 0, pad)).reshape(batch, -1, STRIDE, width + 2)
    means = groups.sum(2) / count.clamp_min(1)[..., None]
    mask = count > 0
    clock = torch.stack((offset + count.cumsum(1), count), -1).float() * 0.08
    content = F.pad(means[..., :width], (0, WIDTH - width))
    values = torch.cat((content, clock, means[..., -2:]), dim=-1)
    return Slots(values.masked_fill(~mask[..., None], 0), mask)


def normalized_slots(slots: Slots, center: Tensor, scale: Tensor) -> Tensor:
    x = slots.values.masked_fill(~slots.valid[..., None], 0)
    return ((x - center) / scale).clamp(-6, 6).masked_fill(~slots.valid[..., None], 0)


def projector(width: int) -> nn.Sequential:
    module = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.LayerNorm(128), nn.Linear(128, 1024))
    nn.init.normal_(module[-1].weight, std=0.02)
    nn.init.zeros_(module[-1].bias)
    return module


class SoftPrefix(nn.Module):
    def __init__(self):
        super().__init__()
        self.arm = "g960"
        self.register_buffer("center", torch.zeros(WIDTH + 4))
        self.register_buffer("scale", torch.ones(WIDTH + 4))
        self.chunk = projector(WIDTH + 4)
        self.summary = projector((WIDTH + 4) * 2)
        self.register_buffer("noisy_token", torch.empty(1, 1, 1024).normal_(std=0.02))

    @classmethod
    def from_training(cls, training: Slots) -> SoftPrefix:
        training.counts()
        active = training.values[training.valid].detach().cpu()
        model = cls()
        model.center.copy_(active.mean(0))
        model.scale.copy_(active.std(0, unbiased=False).clamp_min(0.001))
        return model

    def forward(self, slots: Slots, *, closed: bool = True) -> tuple[Tensor, Tensor]:
        count = slots.counts()
        x = normalized_slots(slots, self.center, self.scale)
        projected = self.chunk(x).masked_fill(~slots.valid[..., None], 0)
        if not closed:
            return projected, slots.valid
        rows = torch.arange(len(x), device=x.device)
        pooled = torch.cat((x.sum(1) / count[:, None], x[rows, count - 1]), dim=-1)
        result = F.pad(projected, (0, 0, 0, 1))
        result[rows, count] = self.summary(pooled)
        mask = torch.arange(result.size(1), device=x.device)[None] <= count[:, None]
        return result, mask

    def inject(self, ids: Tensor, embeddings: Tensor, slots: Slots, zero: bool = False) -> Tensor:
        if (
            zero or ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64)
            or ids.shape != embeddings.shape[:2] or embeddings.ndim != 3
            or embeddings.shape[2] != 1024 or not embeddings.is_floating_point()
            or len(ids) != slots.size(0) or ids.device != embeddings.device
            or ids.device != slots.values.device
        ):
            raise ValueError("Expected aligned Qwen embeddings and an explicit audio mask")
        projected, active = self(slots)
        markers = ids == AUDIO
        if not ((ids == START).sum(1) == 1).all() or not ((ids == END).sum(1) == 1).all():
            raise ValueError("Expected one native audio block")
        positions = torch.arange(ids.shape[1], device=ids.device)[None]
        left = (ids == START).long().argmax(1)[:, None]
        right = (ids == END).long().argmax(1)[:, None]
        if (
            not torch.equal(markers, (positions > left) & (positions < right))
            or not torch.equal(markers.sum(1), active.sum(1))
        ):
            raise ValueError("Invalid number or placement of active audio tokens")
        updates = projected[active].to(embeddings.dtype)
        if not torch.isfinite(updates).all():
            raise FloatingPointError("Nonfinite speech projection")
        x = embeddings.clone()
        x[markers] = updates
        return x


def load_prefix(path: Path, sha256: str, *, arm: str = "g960") -> SoftPrefix:
    if path.is_symlink() or not 0 < path.stat().st_size <= 4 * 1024**2:
        raise ValueError("Unexpected speech checkpoint")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("Speech checkpoint digest changed")
    saved = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    if set(saved) != {"arm", "plan", "state"} or saved["plan"] != PLAN_SHA or saved["arm"] != arm:
        raise ValueError("Wrong speech prefix experiment or arm")
    model = SoftPrefix()
    model.arm = arm
    for name, target in model.state_dict().items():
        value = saved["state"][name]
        if value.dtype != target.dtype or value.shape != target.shape or not torch.isfinite(value).all():
            raise ValueError("Invalid speech prefix parameters")
    model.load_state_dict(saved["state"], strict=True)
    if (model.scale < 0.001).any():
        raise ValueError("Invalid speech normalization")
    return model.eval().requires_grad_(False)


class Utterance:
    def __init__(self, listener):
        if tuple(listener.reader.keys) != VIEWS or listener.reader.rank != 192:
            raise ValueError("Expected the five registered causal listener views")
        self.turn = listener.stream()
        self._tail = np.empty(0, np.float32)
        self._ticks = []
        self._emitted = 0
        self._closed = False
        self._slots = None
        self._scores = None

    @property
    def tick_count(self) -> int:
        return len(self._ticks)

    @property
    def tail_samples(self) -> int:
        return len(self._tail)

    def _pack(self, start: int, end: int, scores: bool) -> Slots:
        trace = self.turn.bridge_ticks()
        if trace.hidden.shape != (self.tick_count, 8):
            raise ValueError("Listener trace lost a complete tick")
        data = trace.hidden[start:end] if scores else torch.from_numpy(np.stack(self._ticks[start:end]))
        return pack(
            data[None], torch.tensor([end - start]), trace.energy[None, start:end],
            trace.quality[None, start:end], offset=start,
        )

    def push(self, pcm16k: np.ndarray) -> Slots | None:
        if self._closed:
            raise RuntimeError("This utterance has ended")
        if pcm16k.ndim != 1 or pcm16k.dtype != np.float32 or not np.isfinite(pcm16k).all():
            raise ValueError("Expected finite mono 16 kHz float32 audio")
        samples = np.concatenate((self._tail, pcm16k))
        end = len(samples) // SAMPLES * SAMPLES
        self._tail = samples[end:].copy()
        try:
            for tick in samples[:end].reshape(-1, SAMPLES):
                self.turn.push(tick)
                self._ticks.append(self.turn.vector().copy())
            ready = self.tick_count // STRIDE * STRIDE
            if ready == self._emitted:
                return None
            result = self._pack(self._emitted, ready, False)
            self._emitted = ready
            return result
        except Exception:
            self._closed = True
            raise

    def finish(self) -> Slots:
        if self._slots is not None:
            return self._slots
        if self._closed or not self.tick_count:
            raise ValueError("No complete audio turn")
        self._closed = True
        result = self._pack(0, self.tick_count, False)
        self._scores = self._pack(0, self.tick_count, True)
        self._slots = result
        return result

    def score_slots(self) -> Slots:
        self.finish()
        return self._scores


class Reply(NamedTuple):
    text: str
    token_ids: tuple[int, ...]
    stopped: bool
    audio_tokens: int


def render(tokenizer, system_prompt, history, user_text, count):
    from .qwen_audio_runtime import render_audio_prompt

    if (
        not isinstance(user_text, str) or not user_text.strip()
        or type(count) is not int or count < 0 or tokenizer.pad_token_id != PAD
        or [tokenizer.convert_tokens_to_ids(t) for t in (
            "<|audio_start|>", "<|audio_pad|>", "<|audio_end|>", "<|im_end|>", "<|endoftext|>"
        )] != [START, AUDIO, END, STOP, PAD]
    ):
        raise ValueError("Incompatible Qwen transcript or vocabulary")
    messages = [{"role": "system", "content": system_prompt}]
    for entry in history:
        messages.append({"role": entry["role"], "content": entry["text"]})
    messages.append({"role": "user", "content": user_text})
    if any("<|" in entry["content"] for entry in messages):
        raise ValueError("Reserved chat marker")
    ids = render_audio_prompt(
        tokenizer, system_prompt=system_prompt, history=history, user_text=user_text,
        num_audio_tokens=count, audio_ids=(START, AUDIO, END),
    )
    if count:
        messages[-1]["content"] = "<|audio_start|>" + "<|audio_pad|>" * count + "<|audio_end|>" + user_text
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    whole = list(tokenizer.encode(text, add_special_tokens=False))
    if ids != whole or ids.count(AUDIO) != count or PAD in ids:
        raise ValueError("Split and whole prompt tokenization disagree")
    if count:
        prefix, suffix = text.split("<|audio_end|>")
        if not suffix.startswith(user_text):
            raise ValueError("The template changed the supplied transcript")

        def encode(part):
            return list(tokenizer.encode(part, add_special_tokens=False))

        if ids != encode(prefix + "<|audio_end|>") + encode(user_text) + encode(suffix[len(user_text):]):
            raise ValueError("Segmented transcription changed tokenization")
    return ids


@torch.inference_mode()
def reply(lm, tokenizer, prefix: SoftPrefix, utterance: Utterance, *, system_prompt, history, user_text) -> Reply:
    if prefix.arm != "g960":
        raise ValueError("The single-turn G960 interface requires the native listener checkpoint")
    if prefix.training or lm.training or prefix.center.device != lm.get_input_embeddings().weight.device:
        raise ValueError("Use an evaluation model and prefix on the same device")
    chunks = utterance.finish()
    count = int(chunks.counts()[0]) + 1
    ids = render(tokenizer, system_prompt, history, user_text, count)
    tokens, lengths = greedy_tokens(lm, torch.tensor([ids]), PAD, (STOP, PAD), 40, prefix, chunks)
    emitted = tuple(tokens[0, :int(lengths[0])].tolist())
    stopped = emitted[-1] in (STOP, PAD)
    body = emitted[:-1] if stopped else emitted
    text = tokenizer.decode(list(body), skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return Reply(text, emitted, stopped, count)
