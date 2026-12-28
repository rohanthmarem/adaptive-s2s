from dataclasses import dataclass

import torch

from .apple_generation import AppleDecoder
from .delivery_tokens import DELIVERIES, SLOTS
from .qwen_audio_bridge import QWEN35_AUDIO_END_ID as END
from .qwen_audio_bridge import QWEN35_AUDIO_PAD_ID as PAD
from .qwen_audio_bridge import QWEN35_AUDIO_START_ID as START

MARKER = "__PHASE6_AUDIO_SLOT__"
RESERVED = (MARKER, "<|", "|>", "<think>", "</think>")
BAND = (START, *([PAD] * SLOTS), END)
HISTORY_MODES = ("off", "words", "audio")
LIMIT = 2


class InvalidDialogue(ValueError):
    pass


def _plain(text):
    if not isinstance(text, str) or not text.strip() or any(x in text for x in RESERVED):
        raise InvalidDialogue("Unusable dialogue text")
    return text.strip()


def _code(code):
    if type(code) is not int or not 0 <= code < len(DELIVERIES):
        raise InvalidDialogue("Unexpected delivery code")
    return code


@dataclass(frozen=True)
class Exchange:
    user: str
    answer: str
    code: int

    def __post_init__(self):
        _plain(self.user)
        _plain(self.answer)
        _code(self.code)


class HeardHistory:
    def __init__(self):
        self.clear()

    def clear(self):
        self._heard = ()
        self._pending = None

    def offer(self, exchange: Exchange):
        if self._pending is not None:
            raise RuntimeError("Unconfirmed exchange")
        self._pending = exchange

    def confirm(self, previous: str | None) -> tuple[Exchange, ...]:
        offered = self._pending
        self._pending = None
        if offered is None or offered.answer != previous:
            self._heard = ()
        else:
            self._heard = (*self._heard, offered)[-LIMIT:]
        return self._heard


@dataclass(frozen=True)
class Dialogue:
    ids: tuple[int, ...]
    codes: tuple[int, ...]
    exchanges: int


def _encode(vocab, system, prior, text, current, remember):
    messages = [{"role": "system", "content": system}]
    codes = []

    def ask(words, code):
        if code is not None:
            words = MARKER + words
            codes.append(code)
        messages.append({"role": "user", "content": words})

    for turn in prior:
        ask(turn.user, turn.code if remember else None)
        messages.append({"role": "assistant", "content": turn.answer})
    ask(text, current)
    prompt = vocab.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    parts = prompt.split(MARKER)
    if len(parts) != len(codes) + 1:
        raise InvalidDialogue("Audio placeholders changed in chat template")
    ids = []
    for i, part in enumerate(parts):
        tokens = vocab.encode(part, add_special_tokens=False)
        if not tokens or any(t in BAND or t < 0 for t in tokens):
            raise InvalidDialogue("Unexpected control token in speech history")
        if i:
            ids.extend(BAND)
        ids.extend(tokens)
    return Dialogue(tuple(ids), tuple(codes), len(prior))


def pack_dialogue(vocab, system, prior, text, current, mode, budget) -> Dialogue:
    if mode not in HISTORY_MODES or any(not isinstance(t, Exchange) for t in prior):
        raise InvalidDialogue("Invalid speech history")
    prior = prior[-LIMIT:] if mode != "off" else ()
    system, text, current = _plain(system), _plain(text), _code(current)
    for start in range(len(prior) + 1):
        packed = _encode(vocab, system, prior[start:], text, current, mode == "audio")
        if len(packed.ids) <= budget:
            return packed
    raise InvalidDialogue("Current turn exceeds the prompt limit")


@torch.inference_mode()
def projected_spans(prompt, width, bridge, slots, zero=False):
    if (
        prompt.ndim != 2
        or prompt.shape[0] != 1
        or not prompt.numel()
        or prompt.dtype not in (torch.int32, torch.int64)
        or torch.any(prompt < 0)
        or bridge.cfg.embedding != width
        or bridge.cfg.pad != PAD
        or slots is None
        or slots.ndim != 2
        or not 1 <= len(slots) <= LIMIT + 1
    ):
        raise ValueError("Expected delivery codes for one dialogue")
    ids = prompt[0].tolist()
    positions = [i for i, t in enumerate(ids) if t == START]
    if (
        len(positions) != len(slots)
        or ids.count(END) != len(slots)
        or ids.count(PAD) != len(slots) * SLOTS
        or any(tuple(ids[i : i + len(BAND)]) != BAND for i in positions)
    ):
        raise ValueError("Audio spans and delivery codes disagree")
    values = bridge(slots, zero=zero).to(device="cpu", dtype=torch.float16)
    if tuple(values.shape) != (len(positions), SLOTS, width) or not torch.isfinite(values).all():
        raise ValueError("Invalid delivery embeddings")
    return [(i + 1, values[j : j + 1].contiguous().numpy()) for j, i in enumerate(positions)]


class DialogueDecoder(AppleDecoder):
    def prefix(self, prompt, pad, bridge=None, slots=None, zero=False):
        if bridge is None or slots is None or slots.ndim == 2 and len(slots) == 1:
            return super().prefix(prompt, pad, bridge, slots, zero)
        import mlx.core as mx

        spans = projected_spans(prompt, self.width, bridge, slots, zero)
        if torch.any((prompt >= self.vocab) | (prompt == pad)):
            raise ValueError("Prompt contains a padded or invalid token")
        ids = mx.array(prompt.to(torch.int32).cpu().numpy())
        base = self.backbone.embed_tokens(ids)
        chunks = []
        cursor = 0
        for pos, code in spans:
            chunks.extend((base[:, cursor:pos], mx.array(code).astype(base.dtype)))
            cursor = pos + SLOTS
        chunks.append(base[:, cursor:])
        return ids, mx.concatenate(chunks, axis=1)
