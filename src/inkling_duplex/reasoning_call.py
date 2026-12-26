from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock

from .engine import PLAIN_ASSISTANT_PROMPTS, Settings, generate_reply
from .llm import StreamStats, Turn
from .policy import ReplyTurn
from .policy_grounding import _ONGOING
from .policy_grounding_live import _TASK
from .policy_grounding_scope import _LANGUAGE, _TRANSFORM
from .reasoning_followup import plan_followup
from .reasoning_lookup import lookup_reference
from .reasoning_records import RecordBook, RecordPlan, Reference, _checked

_YES = {"yes", "correct", "yes please", "that's right", "yes that's right"}
_NO = {"no", "no thanks", "that's wrong", "incorrect"}
_REPEAT = re.compile(
    r"(?:(?:can|could|would) you )?(?:please )?"
    r"(?:repeat (?:it|that)|read (?:it|that) back|say (?:it|that) again)(?: please)?"
)
_UNKNOWN = "I can't verify that detail from this record."
_UNCLEAR = "Could you repeat which detail you need?"


def _snapshot(turns):
    return tuple((t.role, t.text, t.cue_suffix) for t in turns)


def _instruction(turn):
    return turn.role == "user" and any(
        p.search(turn.text.lower()) for p in (_ONGOING, _TASK, _TRANSFORM, _LANGUAGE)
    )


def _intent(text):
    if not isinstance(text, str) or len(text) > 240:
        return ""
    return " ".join(text.strip().rstrip(".!").casefold().replace("’", "'").replace(",", " ").split())


@dataclass(frozen=True)
class _Frame:
    focus: Reference
    last: RecordPlan | None = None
    proposal: RecordPlan | None = None


@dataclass(frozen=True)
class _Response:
    action: str
    phrase: str
    after: _Frame
    cells: tuple[tuple[int, int], ...] = ()


class TrustedCall:
    def __init__(
        self,
        book: RecordBook,
        *,
        key: int,
        selected: str,
        history: Sequence[Turn] = (),
        permitted: Sequence[str] = (),
        selectable: Sequence[int] = (),
    ):
        if isinstance(permitted, str) or len(permitted) > len(book.rows):
            raise ValueError("Pass a sequence of allowed keys")
        if any(t.role not in {"user", "assistant"} for t in history):
            raise ValueError("Expected previously committed dialogue turns")
        if any(not 0 <= j < len(book.columns) for j in selectable):
            raise ValueError("Invalid selectable field")
        indices = []
        for name in (selected, *permitted):
            ref = lookup_reference(book, key, name)
            if not ref or _checked(book.rows[ref.rows[0]][key]) != name:
                raise ValueError("Every allowed key must identify one exact record")
            if ref.rows[0] not in indices:
                indices.append(ref.rows[0])
        self._book = RecordBook(book.columns, [book.rows[i] for i in indices])
        self._original = tuple(indices)
        self._key = key
        self._selectable = tuple(selectable)
        self._anchors = tuple(lookup_reference(self._book, key, row[key]) for row in self._book.rows)
        self._frame = _Frame(self._anchors[0])
        self._expected = _snapshot(history)
        self._blocked = any(_instruction(t) for t in history)
        self._busy = False
        self._closed = False
        self._lock = Lock()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._expected = ()

    def _answer(self, plan, action="answer"):
        cells = tuple((self._original[i], j) for i, j in plan.cells)
        return _Response(action, plan.direct_reply, _Frame(plan.state, plan), cells)

    def _plan(self, text, alternatives, uncertain):
        frame = self._frame
        reset = _Frame(self._anchors[frame.focus.rows[0]])
        if uncertain or len(alternatives) > 8:
            return _Response("clarify", _UNCLEAR, reset)
        commands = {_intent(v) for v in (text, *alternatives)}
        if frame.proposal:
            if commands <= _YES:
                return self._answer(frame.proposal)
            if commands <= _NO:
                return _Response("decline", "Okay, I'll stay with the previous entry.", reset)
            if commands & (_YES | _NO):
                return _Response("clarify", _UNCLEAR, reset)
        if all(_REPEAT.fullmatch(s.rstrip("?")) for s in commands):
            return (
                self._answer(frame.last, "readback") if frame.last else _Response("unknown", _UNKNOWN, reset)
            )
        protected = ReplyTurn.parse(text).protected(())
        if protected and protected.action == "hold":
            return _Response("hold", "", reset)
        if protected and protected.action == "decline":
            return _Response("decline", protected.direct_reply, reset)
        plan = plan_followup(
            text,
            book=self._book,
            key=self._key,
            state=frame.focus,
            selectable=self._selectable,
            alternatives=alternatives,
        )
        if not plan:
            return _Response("unknown", _UNKNOWN, reset)
        if plan.action != "answer":
            return _Response(plan.action, plan.direct_reply, reset)
        if plan.state.rows != frame.focus.rows:
            name = self._book.rows[plan.state.rows[0]][self._key]
            return _Response("clarify", f"Do you mean {name}?", _Frame(frame.focus, proposal=plan))
        return self._answer(plan)

    def _send(self, history, on_phrase, decision, final, uncertain, alternatives):
        def mark(action, cells=()):
            if decision is not None:
                decision.update(source="trusted_record", action=action, cells=cells)

        if not final:
            mark("partial")
            return StreamStats()
        snapshot = _snapshot(history)
        with self._lock:
            if self._busy:
                mark("busy")
                return StreamStats()
            if self._closed or snapshot[:-1] != self._expected:
                self._closed = True
            self._busy = True
        accepted = False
        try:
            response = (
                _Response("unknown", _UNKNOWN, self._frame)
                if self._closed
                else self._plan(snapshot[-1][1], tuple(alternatives), uncertain)
            )
            mark(response.action, response.cells)
            if response.phrase:
                accepted = on_phrase(response.phrase, 0.0) is not False
            return StreamStats()
        finally:
            with self._lock:
                self._busy = False
                if accepted and not self._closed:
                    self._expected = (*snapshot, ("assistant", response.phrase, ""))
                    self._frame = response.after
                else:
                    self._closed = True
                    self._expected = ()


def generate_trusted_reply(
    llm,
    settings: Settings,
    history: list[Turn],
    on_phrase,
    *,
    context: TrustedCall | None = None,
    final: bool = True,
    uncertain: bool = False,
    alternatives: Sequence[str] = (),
    on_preview=None,
    span=None,
    check=None,
    decision=None,
) -> StreamStats:
    if (
        context is not None
        and settings.use_grounding
        and settings.system in PLAIN_ASSISTANT_PROMPTS
        and history
        and history[-1].role == "user"
        and not context._blocked
    ):
        if not final or not _instruction(history[-1]):
            return context._send(history, on_phrase, decision, final, uncertain, alternatives)
        context.close()
    return generate_reply(
        llm,
        settings,
        history,
        on_phrase,
        on_preview=on_preview,
        span=span,
        check=check,
        decision=decision,
    )
