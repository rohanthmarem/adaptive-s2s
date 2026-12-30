from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from . import reasoning_softprefix as p97
from .prefix_reply import PrefixReplies, RESERVED
from .tone_reply import _digest


MAX_BYTES = 65536
MAX_PROMPT = 224
ROLE_MARKERS = re.compile(
    r"(?:[\[<]\s*/?\s*(?:system|developer|assistant|user|tool|sys|inst)(?:\b|_)"
    r"|^\s*(?:system|developer|assistant|user|tool)\s*:)", re.IGNORECASE
)


def _object(pairs):
    item = dict(pairs)
    if len(item) != len(pairs):
        raise ValueError("Duplicate history field")
    return item


def _entry(item):
    if type(item) is not dict or set(item) != {"role", "text"}:
        raise ValueError("Expected only role and text in a history entry")
    role, text = item["role"], item["text"]
    if type(role) is not str or role not in ("assistant", "user"):
        raise ValueError("Invalid history role")
    if (type(text) is not str or not text.strip() or len(text) > MAX_BYTES
            or any(unicodedata.category(c) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for c in text)):
        raise ValueError("Expected nonempty history text without control characters")
    checked = unicodedata.normalize("NFKC", text)
    if RESERVED.search(checked) or ROLE_MARKERS.search(checked):
        raise ValueError("Reserved marker in conversation history")
    return role, text


@dataclass(frozen=True, slots=True, init=False, repr=False)
class History:
    _entries: tuple[tuple[str, str], ...]
    sha256: str

    def __init__(self, entries):
        if type(entries) not in (list, tuple) or not entries:
            raise ValueError("Caller history is required")
        snapshot = []
        size = 0
        for item in entries:
            role, text = _entry(item)
            if snapshot and snapshot[-1][0] == role:
                raise ValueError("History roles must alternate")
            size += len(text)
            if size > MAX_BYTES:
                raise ValueError("History is too large")
            snapshot.append((role, text))
        if snapshot[-1][0] != "assistant":
            raise ValueError("History must alternate and end with the assistant")
        object.__setattr__(self, "_entries", tuple(snapshot))
        canonical = json.dumps(
            self._messages(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
        if len(canonical) > MAX_BYTES:
            raise ValueError("History is too large")
        object.__setattr__(self, "sha256", hashlib.sha256(canonical).hexdigest())

    @classmethod
    def from_file(cls, path: Path) -> History:
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected a regular local history file")
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("History file is too large")
        try:
            entries = json.loads(raw.decode("utf-8"), object_pairs_hook=_object)
        except (ValueError, RecursionError):
            raise ValueError("Invalid UTF-8 history JSON or duplicate field") from None
        return cls(entries)

    def _messages(self):
        return [{"role": role, "text": text} for role, text in self._entries]

    def identity(self):
        count = len(self._entries)
        return {"sha256": self.sha256, "count": count,
                "support": "training_format" if count == 1 else "extrapolation"}

    def render(self, vocab, system, user_text, count):
        if type(count) is not int or not 0 <= count <= MAX_PROMPT or count == 1:
            raise ValueError("Expected a text bypass or complete audio slots and summary")
        ids = p97.render(vocab, system, self._messages(), user_text, count)
        if not 1 <= len(ids) <= MAX_PROMPT:
            raise ValueError("Caller history exceeds the P97 prompt budget")
        return ids


class _HistoryTurn(PrefixReplies):
    def __init__(self, agent, history):
        super().__init__(agent.worker, agent.source, agent.generator, agent.vocab, agent.system,
                         control=agent.control, audit=agent.audit)
        self._owner = agent
        self._origin = agent._generation
        self._history = history
        self._once = Lock()
        self._proof = None
        self.render = self._render

    def _render(self, vocab, system, prior, user_text, count):
        if prior != [] or vocab is not self.vocab or system != self.system:
            raise ValueError("Unexpected second source of prior context")
        ids = self._history.render(vocab, system, user_text, count)
        if self._proof is not None:
            if (not self.audit or self.control != "audio" or count != 0
                    or self._proof["text_prompt_sha256"] != _digest(ids, "<i8")):
                raise ValueError("Text reset probe changed history or transcript")
            return ids
        if bool(count) != (self.control == "audio"):
            raise ValueError("Wrong prompt control")
        span = None
        text = ids
        if count:
            start = ids.index(p97.START) + 1
            end = start + count
            if ids[start:end] != [p97.AUDIO] * count or ids[end] != p97.END:
                raise ValueError("Unexpected audio span")
            span = [start, end]
            text = self._history.render(vocab, system, user_text, 0)
        self._proof = {
            "history": self._history.identity(), "audio_span": span,
            "text_prompt_sha256": _digest(text, "<i8"), "text_prompt_tokens": len(text),
        }
        return ids

    def __call__(self, turn, current):
        if not self._once.acquire(blocking=False):
            raise RuntimeError("Bind a new history snapshot for each turn")
        generation = self._generation

        def valid():
            return generation is self._generation and self._origin is self._owner._generation and current()

        try:
            result = super().__call__(turn, valid)
            return result if valid() else None
        finally:
            if self._proof is not None and self.measurements:
                self.measurements[-1].update(self._proof)
            self.generator = None
            self.render = None
            self._history = None

    def deliver_phrases(self, turn, current, submit):
        raise ValueError("Caller history requires complete delivery")


def bind_history(agent: PrefixReplies, *, history) -> PrefixReplies:
    if type(agent) is not PrefixReplies:
        raise ValueError("Bind history only to an original P103 reply agent")
    snapshot = history if type(history) is History else History(history)
    return _HistoryTurn(agent, snapshot)


def reply_with_history(agent: PrefixReplies, turn, *, history, current) -> str | None:
    return bind_history(agent, history=history)(turn, current)
