from __future__ import annotations

import re
from dataclasses import dataclass
from threading import Lock

_WORD = r"[A-Za-z]+(?:['’-][A-Za-z]+)*"
_PHRASE = re.compile(rf"{_WORD}(?:[,;]? {_WORD})*")
_BOUNDARY = re.compile(r"[,;] (?=[A-Za-z])")
_EXCLUDED = frozenset((
    "a about absolutely actually again ah all also am an and any are as at be because been "
    "being but by can certainly could course dear did do does doing else exactly for from get "
    "got great had have has he hello her here hey hi him his hmm how i i'd i'll i'm i've if "
    "in indeed into is it it's its just know like look may me mean might more my no now of oh "
    "ok okay on one or our out really right see she so some sorry sounds sure that that's the "
    "their them then there there's these they this to too totally uh um understand up us very "
    "was we we'll we're well were what what's when where which who why will with would wow "
    "yeah yep yes you you'd you'll you're you've your "
).split())


def _content(words):
    terms = {word.rstrip(",;").lower().replace("’", "'") for word in words}
    return sum(sum(c.isalpha() for c in term) >= 3 for term in terms - _EXCLUDED)


def _first_head(text):
    reason = "no_boundary"
    for match in _BOUNDARY.finditer(text):
        head = text[:match.start()]
        if not _PHRASE.fullmatch(head):
            return None, "unsafe"
        words = head.split(" ")
        if len(words) > 8:
            return None, "head_length"
        if len(words) < 5:
            reason = "head_length"
        elif _content(words) < 2:
            reason = "filler"
        else:
            return text[:match.start() + 1], "eligible"
    return None, reason


@dataclass(frozen=True)
class PrivateHead:
    text: str
    tokens_seen: int


@dataclass(frozen=True)
class ReplyPlan:
    text: str
    parts: tuple[str, ...]
    reason: str
    structural: bool


def _authorize(text, proposal, invalidated):
    def whole(reason):
        return ReplyPlan(text, (text,), reason, bool(_BOUNDARY.search(text)))

    head, reason = _first_head(text)
    if not head:
        return whole(reason)
    if invalidated or not proposal or proposal.text != head:
        return whole("unstable")
    tail = text[len(head) + 1:]
    body = tail[:-1] if tail.endswith((".", "?", "!")) else tail
    if not _PHRASE.fullmatch(body):
        return whole("unsafe")
    words = body.split(" ")
    if len(words) < 3:
        return whole("tail_length")
    if not _content(words):
        return whole("filler")
    return ReplyPlan(text, (head, tail), "eligible", True)


class ConfirmedReplies:
    def __init__(self):
        self._lock = Lock()
        self._active = None
        self._ready = None

    def begin(self, vocab, stops, *, endpoint_confirmed: bool, final_asr: bool):
        if endpoint_confirmed is not True or final_asr is not True:
            raise ValueError("Requires a confirmed endpoint and final recognition")
        turn = _Turn(self, vocab, tuple(stops))
        with self._lock:
            self._active = turn
            self._ready = None
        return turn

    def cancel(self, turn):
        with self._lock:
            if self._active is turn:
                self._active = self._ready = None

    def take(self, turn) -> ReplyPlan | None:
        with self._lock:
            if self._active is not turn:
                return None
            plan, self._ready = self._ready, None
            return plan


class _Turn:
    def __init__(self, owner, vocab, stops):
        if not stops or any(type(t) is not int or t < 0 for t in stops):
            raise ValueError("Invalid stop tokens")
        self.owner = owner
        self.vocab = vocab
        self.stops = stops
        self._ids = []
        self._proposal = None
        self._invalidated = False
        self._finished = False

    def observe(self, token: int) -> PrivateHead | None:
        from scripts.v6_reply import MARKERS

        if self._finished or (self._ids and self._ids[-1] in self.stops):
            self._finished = True
            raise ValueError("Generation has already ended")
        if type(token) is not int or token < 0 or len(self._ids) >= 40:
            self._finished = True
            raise ValueError("Invalid generation step")
        self._ids.append(token)
        if token in self.stops or self._invalidated:
            return None
        if token in self.vocab.all_special_ids:
            self._invalidated = True
            return None
        raw = self.vocab.decode(
            self._ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        text = raw.lstrip()
        if ("\ufffd" in raw or any(ord(c) < 32 or ord(c) == 127 for c in raw)
                or any(marker in raw for marker in MARKERS)):
            self._invalidated = True
        elif self._proposal:
            self._invalidated = not text.startswith(self._proposal.text + " ")
        else:
            head, _ = _first_head(text)
            with self.owner._lock:
                if head and self.owner._active is self:
                    self._proposal = PrivateHead(head, len(self._ids))
                    return self._proposal
        return None

    def finish(self, tokens) -> str:
        from scripts.v6_reply import decode

        if self._finished:
            raise ValueError("Generation has already ended")
        self._finished = True
        if list(tokens) != self._ids:
            raise ValueError("Observed tokens differ from final generation")
        result = decode(self.vocab, self._ids, self.stops)
        if not result["speakable"]:
            return "limited" if result["limited"] else "blocked"
        plan = _authorize(result["text"], self._proposal, self._invalidated)
        with self.owner._lock:
            if self.owner._active is not self:
                return "cancelled"
            self.owner._ready = plan
        return plan.reason
