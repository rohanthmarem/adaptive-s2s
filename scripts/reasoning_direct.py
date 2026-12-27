from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from inkling_duplex.llm import END, TEXT, USER, VOICE_PERSONA, render_header

BRIEF = (
    "Give the result in a short spoken answer, including any necessary unit. "
    "Ask a question only if an essential detail is missing. Keep any checks brief and private."
)
SECOND_READING = "\n\n[Same utterance, repeated for review]\n"
FORCED_TEXT = (200001, 200004)
MAX_INPUT = 256


class Vocabulary(Protocol):
    def tokenize(self, text: str) -> list[int]: ...

    def ordinary(self, text: str) -> list[int]: ...

    def decode(self, ids: tuple[int, ...]) -> str: ...


@dataclass(frozen=True)
class Arm:
    name: str
    system: str
    effort: float
    native: bool = False
    repeat: bool = False


ARMS = (
    Arm("voice", VOICE_PERSONA, 0.0),
    Arm("brief", BRIEF, 0.0),
    Arm("blocked", BRIEF, 0.9),
    Arm("native", BRIEF, 0.9, native=True),
    Arm("reread", BRIEF, 0.0, repeat=True),
)


@dataclass(frozen=True)
class Request:
    arm: Arm
    status: str
    prefix_tokens: int = 0
    input_tokens: int = 0
    ids: tuple[int, ...] = field(default=(), repr=False)

    def decoder_record(self, key: str) -> tuple[str, str, int, tuple[int, ...]]:
        if self.status != "ready" or not self.ids:
            raise ValueError("Unavailable requests stay in the denominator and cannot be decoded")
        return key, "native" if self.arm.native else "direct", self.prefix_tokens, self.ids


def order(position: int) -> tuple[Arm, ...]:
    if type(position) is not int or position < 0:
        raise ValueError("Expected a nonnegative trial position")
    shift, reverse = divmod(position, 2)
    sequence = tuple(ARMS[(i + shift) % len(ARMS)] for i in (0, 1, 4, 2, 3))
    return sequence[::-1] if reverse else sequence


def prepare(text: str, arm: Arm, vocab: Vocabulary) -> Request:
    if arm not in ARMS:
        raise ValueError("Unregistered direct reasoning arm")
    if not text.strip():
        return Request(arm, "empty")
    if "<|" in text or "|>" in text or SECOND_READING.strip() in text:
        return Request(arm, "reserved_marker")
    body = text + SECOND_READING + text if arm.repeat else text
    header = render_header(arm.system, arm.effort) + USER + TEXT
    prefix = tuple(vocab.tokenize(header))
    content = tuple(vocab.ordinary(body))
    if prefix[-2:] != (200000, 200004) or tuple(vocab.tokenize(END)) != (200010,):
        raise ValueError("Unexpected Inkling vocabulary")
    if not content or any(type(i) is not int or not 0 <= i < 199998 for i in content):
        raise ValueError("Invalid ordinary user tokens")
    if vocab.decode(content) != body:
        raise ValueError("Transcript changed in tokenization")
    ids = prefix + content + (200010,)
    if not arm.native:
        ids += FORCED_TEXT
    if len(ids) > MAX_INPUT:
        return Request(arm, "too_long", len(prefix), len(ids))
    if len(ids) < len(prefix) + 3:
        return Request(arm, "too_short", len(prefix), len(ids))
    return Request(arm, "ready", len(prefix), len(ids), ids)
