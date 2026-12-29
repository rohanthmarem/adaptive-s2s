from __future__ import annotations

import re
from threading import Lock
from typing import Literal

from .phrases import AMBIGUOUS_END, CLAUSE_END, plain_typography


_UNSAFE = re.compile(
    r"<[a-zA-Z/!?|]|\|>|\[\[|\]\(|__PHASE6_AUDIO_SLOT__|"
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069\ud800-\udfff]"
)
_WORD = re.compile(r"[a-zA-Z0-9]")
_ITEM = re.compile(r"[(\[]?(?:\d+|[a-z]|[ivxlcdm]+)[.)\]]", re.I)
_PREFIX = re.compile(
    r"(?:[a-z]\.)+|(?:mx|rev|hon|capt|gen|lt|sgt|col|gov|sen|rep|dept|fig|ext|apt|blvd|"
    r"approx|incl|ref|vol|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\."
)
_SUFFIX = {"a.m.", "p.m.", "etc.", "inc.", "ltd.", "co.", "ave.", "rd.", "min.", "sec."}
_HANGING = frozenset(
    "a an the my your his her their this that its our and but or if nor when so as to at by of on "
    "for from with in into through about without is was are were be been have has had do did does "
    "can could would should will might not no never just very".split()
)
_PAIRS = {"(": ")", "[": "]", "{": "}", "«": "»", '"': '"', "'": "'"}
_CLOSERS = "\"')]}»*_~`"
_TARGET_WORDS = 14
_MAX_WORDS = 18


def _balance(stack, word):
    for index, char in enumerate(word):
        if char == "'" and index and word[index - 1].isalnum() and word[index + 1:index + 2].isalnum():
            continue
        if stack and stack[-1] == char:
            stack.pop()
        elif char in _PAIRS and (char not in "\"'" or not index or not word[index - 1].isalnum()):
            stack.append(_PAIRS[char])


def _protected(left, right):
    if left in _SUFFIX or left == "no.":
        return not right[:1].isupper()
    if _PREFIX.fullmatch(left.rstrip(",")) or left.endswith(("...", "…")):
        return True
    if AMBIGUOUS_END.search(left):
        return not (left.endswith(".") and left[-2].isdigit() and right[:1].isupper())
    if not right and ("@" in left or "://" in left or left.startswith("www.")):
        return True
    return False


def _release(word, right, line, count, enclosed, capped):
    bare = word.rstrip(_CLOSERS)
    left = bare.lstrip("([{\"'«*_").lower()
    if enclosed or _protected(left, right):
        return False
    attached = bare != word and right[:1].islower()
    if left.endswith((".", "!", "?")) and not attached:
        return True
    if left.rstrip(",;:") in _HANGING or left.endswith("n't"):
        return False
    if capped:
        return line and not CLAUSE_END.search(bare + " ")
    if line:
        return True
    if attached or right.startswith((",", ";", ":")):
        return False
    if CLAUSE_END.search(bare + " "):
        return count >= (5 if left.endswith(",") else 4)
    return (
        count >= _TARGET_WORDS
        and not left[-1:].isdigit()
        and not left.endswith(("$", "£", "€"))
        and not right[:1].isdigit()
    )


def _boundaries(text, opened, capped, partial):
    words = list(re.finditer(r"\S+", plain_typography(text)))
    last = next((i for i in reversed(range(len(words))) if _WORD.search(words[i][0])), -1)
    stack = list(opened)
    count = 0
    for i, match in enumerate(words):
        if not capped and i >= last:
            break
        if partial and match.end() == len(text):
            break
        following = words[i + 1] if i + 1 < len(words) else None
        right = following[0].lstrip("([{\"'«*_") if following else ""
        gap = text[match.end():following.start() if following else len(text)]
        word = match[0]
        _balance(stack, word)
        count += bool(_WORD.search(word))
        if not count:
            continue
        line = "\n" in gap or "\r" in gap
        item = _ITEM.fullmatch(word) and (count == 1 or words[i - 1][0].endswith(":"))
        deadline = not capped and count >= _MAX_WORDS
        if deadline or (not item and _release(word, right, line, count, bool(stack), capped)):
            yield match.end(), tuple(stack)
            count = 0


class SpokenReply:
    def __init__(self):
        self._lock = Lock()
        self._committed = ""
        self._opened = ()
        self.closed = False
        self.cancelled = False
        self.tail = ""

    @property
    def incomplete(self) -> bool:
        return bool(self.tail)

    def cancel(self) -> None:
        with self._lock:
            if not self.closed:
                self.closed = self.cancelled = True

    def feed(self, snapshot: str, finish_reason: Literal["stop", "length"] | None = None) -> list[str]:
        with self._lock:
            if self.closed:
                return []
            try:
                return self._feed(snapshot, finish_reason)
            except ValueError:
                self.closed = True
                raise

    def _feed(self, snapshot, finish_reason):
        if not isinstance(snapshot, str) or finish_reason not in (None, "stop", "length"):
            raise ValueError("Expected cumulative decoded text and a valid finish reason")
        if _UNSAFE.search(snapshot):
            raise ValueError("Unsafe control or markup in spoken reply")
        cursor = len(self._committed)
        if not snapshot.startswith(self._committed) or (
            cursor and cursor < len(snapshot) and not snapshot[cursor].isspace()
        ):
            raise ValueError("Reply revised already submitted text or its word boundary")

        pending, replacement, _ = snapshot[cursor:].partition("\ufffd")
        if replacement and finish_reason == "stop":
            raise ValueError("Incomplete UTF-8 at natural stop")
        parts = []
        start = 0
        cuts = _boundaries(pending, self._opened, finish_reason == "length", bool(replacement))
        for end, opened in cuts:
            parts.append(" ".join(pending[start:end].split()))
            start = end
            self._opened = opened
        self._committed = snapshot[:cursor + start]
        if finish_reason:
            self.closed = True
            remainder = snapshot[cursor + start:].strip()
            if finish_reason == "stop" and _WORD.search(remainder):
                parts.append(" ".join(remainder.split()))
            else:
                self.tail = remainder
        return parts
