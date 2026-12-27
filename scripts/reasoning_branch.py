from __future__ import annotations

import ctypes
import json
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from hashlib import sha256
from typing import Protocol

from inkling_duplex.llm import (
    END,
    MODEL,
    TEXT,
    USER,
    Turn,
    render_header,
    render_prompt,
)

Tokens = tuple[int, ...]
Encode = Callable[[str], Sequence[int]]
OPEN = USER + TEXT
ANSWER = END + MODEL + TEXT
NEXT = END + OPEN
SNAPSHOT_LIMIT = 64 << 20


def ids(encode: Encode, text: str) -> Tokens:
    result = tuple(encode(text))
    if not result or any(type(t) is not int or not 0 <= t < 200058 for t in result):
        raise ValueError("Invalid Inkling token sequence")
    return result


def check_text(text):
    if not isinstance(text, str) or not text.strip() or "<|" in text:
        raise ValueError("Unframed or empty text")
    text.encode()


@dataclass(frozen=True, slots=True)
class Identity:
    session: str
    instance: str
    weights: str
    adapters: str
    tokenizer: str
    execution: str
    generation: str
    revision: int
    turn: int
    sequence: int = 0
    context: int = 2048
    reserve: int = 56

    def __post_init__(self):
        for key in (
            self.session,
            self.instance,
            self.weights,
            self.adapters,
            self.tokenizer,
            self.execution,
            self.generation,
        ):
            if type(key) is not str or not key.strip():
                raise ValueError("An identity component is missing")
        for value in (self.revision, self.turn, self.sequence, self.context, self.reserve):
            if type(value) is not int or value < 0:
                raise ValueError("Invalid sequence or epoch")
        if not 0 < self.reserve < self.context:
            raise ValueError("Context needs room for generation")


@dataclass(frozen=True, slots=True)
class Primer:
    owner: Identity
    text: str
    tokens: Tokens

    @classmethod
    def prepare(cls, owner, system, history, encode, effort=0.0):
        check_text(system)
        previous = []
        for prior in history:
            if prior.role not in ("user", "assistant"):
                raise ValueError("Unexpected role")
            check_text(prior.rendered_text)
            previous.append((USER if prior.role == "user" else MODEL) + TEXT + prior.rendered_text + END)
        anchor = render_header(system, effort) + "".join(previous) + OPEN
        return cls(owner, anchor, ids(encode, anchor))


@dataclass(frozen=True, slots=True)
class Request:
    owner: Identity
    transcript: str
    cue: str
    anchor: str
    base: Tokens
    prompt: str
    tokens: Tokens
    retained: str

    @classmethod
    def build(
        cls,
        owner: Identity,
        system: str,
        history: Sequence[Turn],
        user: Turn,
        rendered: Turn,
        *,
        retain_cues: bool,
        encode: Encode,
        effort: float = 0.0,
        primer: Primer | None = None,
    ):
        check_text(system)
        if user.role != "user" or rendered.role != "user":
            raise ValueError("Expected the final user turn")
        for text in (user.text, rendered.rendered_text):
            check_text(text)
        if user.cue_suffix:
            check_text(user.cue_suffix)
            if json.JSONDecoder().raw_decode(user.cue_suffix)[0] != user.text:
                raise ValueError("Cue points to another transcript")
        if rendered.cue_suffix and rendered.cue_suffix != user.cue_suffix:
            raise ValueError("Different cue on the rendered turn")
        if not rendered.cue_suffix:
            clean = " ".join(user.text.split())
            if rendered.text not in (user.text, clean) and not rendered.text.startswith(clean + " ["):
                raise ValueError("Rendered words do not match the transcript")
        primer = primer or Primer.prepare(owner, system, history, encode, effort)
        anchor = primer.text
        prompt = render_prompt(system, [*history, rendered], effort)
        if primer.owner != owner or prompt != anchor + rendered.rendered_text + ANSWER:
            raise ValueError("The final system or history differs from the prepared prefix")
        base = primer.tokens
        tail = ids(encode, rendered.rendered_text + ANSWER)
        if base[-2:] != (200000, 200004) or tail[-3:] != (200010, 200001, 200004):
            raise ValueError("Wrong Inkling prompt boundary")
        retained = user.rendered_text if retain_cues else user.text
        return cls(owner, user.text, user.cue_suffix, anchor, base, prompt, base + tail, retained)

    @property
    def transient(self):
        return self.prompt != self.anchor + self.retained + ANSWER

    def next_primer(self, spoken: str):
        check_text(spoken)
        return self.anchor + self.retained + ANSWER + spoken + NEXT

    def tail(self, spoken: str, encode: Encode):
        check_text(spoken)
        result = ids(encode, self.retained + ANSWER + spoken + NEXT)
        if result[-3:] != (200010, 200000, 200004):
            raise ValueError("Wrong next user boundary")
        return result


@dataclass(frozen=True, slots=True)
class Receipt:
    request: Request
    spoken: str
    next_primer: str
    endpoint_released: bool
    reply_complete: bool


@dataclass(frozen=True, slots=True)
class Cursor:
    owner: Identity
    tokens: Tokens


class Slot(Protocol):
    lock: AbstractContextManager

    def cursor(self) -> Cursor: ...
    def size(self) -> int: ...
    def save(self, target: bytearray) -> int: ...
    def clear(self) -> None: ...
    def restore(self, source: bytearray, base: Tokens) -> int: ...
    def prime(self, suffix: Tokens) -> None: ...


@dataclass(frozen=True, slots=True, eq=False)
class Ticket:
    status: str
    size: int = 0


@dataclass(slots=True)
class _Held:
    ticket: Ticket
    request: Request
    data: bytearray
    digest: bytes


def erase(buffer: bytearray):
    if buffer:
        ctypes.memset(ctypes.addressof(ctypes.c_ubyte.from_buffer(buffer)), 0, len(buffer))


class Branch:
    def __init__(self, slot: Slot, encode: Encode, max_bytes: int = SNAPSHOT_LIMIT):
        if type(max_bytes) is not int or not 0 < max_bytes <= SNAPSHOT_LIMIT:
            raise ValueError("Expected a bounded state allowance")
        self.slot = slot
        self.encode = encode
        self.limit = max_bytes
        self._held: _Held | None = None

    def _drop(self):
        if self._held:
            erase(self._held.data)
            self._held = None

    def cancel(self, ticket: Ticket):
        with self.slot.lock:
            if self._held and self._held.ticket is ticket:
                self._drop()

    def before_reply(self, request: Request) -> Ticket:
        with self.slot.lock:
            expected = Cursor(request.owner, request.base)
            if self.slot.cursor() != expected:
                return Ticket("different_prefix")
            self._drop()
            if not request.transient:
                return Ticket("ordinary_append")
            if len(request.tokens) + request.owner.reserve > request.owner.context:
                return Ticket("context_limit")
            size = self.slot.size()
            if type(size) is not int or not 0 < size <= self.limit:
                return Ticket("state_limit")
            data = bytearray(size)
            try:
                if self.slot.save(data) != size or len(data) != size or self.slot.cursor() != expected:
                    return Ticket("failed_capture")
                ticket = Ticket("captured", size)
                self._held = _Held(ticket, request, data, sha256(data).digest())
                return ticket
            finally:
                if self._held is None:
                    erase(data)

    def after_release(self, ticket: Ticket, authorized: Callable[[], Receipt | None]) -> str:
        with self.slot.lock:
            held = self._held
            if not held or held.ticket is not ticket:
                return "inactive"
            self._held = None
            try:
                return self._finish(held, authorized())
            finally:
                erase(held.data)

    def _finish(self, held: _Held, receipt: Receipt | None):
        request = held.request
        if (
            receipt is None
            or receipt.endpoint_released is not True
            or receipt.reply_complete is not True
            or receipt.request != request
        ):
            return "unauthorized"
        try:
            if request.next_primer(receipt.spoken) != receipt.next_primer:
                return "different_history"
            tail = request.tail(receipt.spoken, self.encode)
        except ValueError:
            return "invalid_text"
        current = self.slot.cursor()
        if current.owner != request.owner or current.tokens[: len(request.tokens)] != request.tokens:
            return "different_reply"
        target = request.base + tail
        if len(target) >= request.owner.context or len(current.tokens) >= request.owner.context:
            return "context_limit"
        if current.tokens == target[: len(current.tokens)]:
            return "ordinary_append"
        if sha256(held.data).digest() != held.digest:
            return "corrupt"
        installed = False
        try:
            self.slot.clear()
            if self.slot.restore(held.data, request.base) != held.ticket.size or self.slot.cursor() != Cursor(
                request.owner, request.base
            ):
                return "failed_restore"
            self.slot.prime(tail)
            installed = self.slot.cursor() == Cursor(request.owner, target)
            return "primed" if installed else "failed_prime"
        finally:
            if not installed:
                self.slot.clear()
