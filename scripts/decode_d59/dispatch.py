from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns

from adaptive_s2s.textutil import tokens
from inkling_duplex.first_sentence import CAP, FirstSentence, Proposal, native_sentences
from inkling_duplex.phrases import plain_typography
from inkling_duplex.sentence_preview import STOPS, Revocation, _Request
from inkling_duplex.spoken_reply import SpokenReply, _balance, _MAX_WORDS, _WORD
from scripts.reasoning_audio_repair.common import require, sha


def split_at(first, prefix):
    if not first.startswith(prefix + " "):
        return None
    rest = first[len(prefix) + 1:]
    if (rest != rest.strip() or not tokens(rest) or not tokens(prefix)
            or native_sentences(prefix) != (prefix,) or native_sentences(rest) != (rest,)):
        return None
    return prefix, rest


@dataclass(frozen=True)
class Choice:
    route: str
    reason: str
    prefix: Proposal | None
    natural: Proposal | None
    pieces: tuple[str, ...]

    def note(self):
        return {
            "route": self.route, "reason": self.reason,
            "prefix_after": self.prefix.after_ids if self.prefix else None,
            "natural_after": self.natural.after_ids if self.natural else None,
            "prefix_sha256": sha(self.prefix.sentence.encode()) if self.prefix else None,
            "natural_sha256": sha(self.natural.sentence.encode()) if self.natural else None,
            "pieces_sha256": [sha(s.encode()) for s in self.pieces],
        }


class Boundary:
    def __init__(self, vocab):
        self.vocab = vocab
        self.ids = []
        self.prefix = None
        self.reason = None
        self.reader = SpokenReply()

    def observe(self, token, natural):
        if self.reason:
            return None
        if natural and self.prefix is None:
            self.reason = "no_earlier_clause"
            return None
        if token in self.vocab.all_special_ids or not 0 <= token < 248044 or len(self.ids) >= CAP - 1:
            self.reason = "invalid_id"
            return None
        self.ids.append(token)
        snapshot = self.vocab.decode(
            self.ids.copy(), skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        try:
            parts = self.reader.feed(snapshot)
        except ValueError:
            self.reason = "changed" if self.prefix else "unsafe"
            return None
        if self.prefix or not parts:
            return None
        prefix = parts[0]
        words = plain_typography(prefix).split()
        stack = []
        for word in words:
            _balance(stack, word)
        if "\ufffd" in snapshot:
            self.reason = "partial_utf8"
        elif sum(bool(_WORD.search(word)) for word in words) >= _MAX_WORDS:
            self.reason = "forced"
        elif stack:
            self.reason = "enclosed"
        elif not (heads := native_sentences(snapshot)) or not split_at(heads[0], prefix):
            self.reason = "not_internal"
        else:
            self.prefix = Proposal(prefix, len(self.ids))
            return self.prefix
        return None

    def choose(self, status, sentences, natural):
        self.reader.cancel()
        if status != "accepted":
            return Choice("refused", status, self.prefix, natural, ())
        reason = self.reason
        if self.prefix is None:
            reason = reason or "missing"
        elif natural is None or len(sentences) < 2:
            reason = "no_natural"
        elif reason is None:
            head = split_at(sentences[0], self.prefix.sentence)
            if head and self.prefix.after_ids < natural.after_ids and sentences[0] == natural.sentence:
                return Choice("clause", "clause", self.prefix, natural, (*head, *sentences[1:]))
            reason = "changed"
        return Choice("natural", reason, self.prefix, natural, sentences)


def inspect_prefix(vocab, observed, text):
    from inkling_duplex.first_sentence import _head

    require(1 < len(observed) <= CAP and observed[-1] in STOPS, "missing_stop")
    boundary, detector = Boundary(vocab), FirstSentence(vocab)
    natural = None
    triples = set()
    try:
        for i, token in enumerate(observed[:-1]):
            require(type(token) is int and 0 <= token < 248044 and token not in vocab.all_special_ids,
                    "nonordinary_id")
            if i >= 2:
                triple = tuple(observed[i - 2:i + 1])
                require(triple not in triples, "repeated_trigram")
                triples.add(triple)
            if natural is None:
                natural = detector.observe(token)
            boundary.observe(token, natural)
        decoded = vocab.decode(list(observed[:-1]), skip_special_tokens=False, clean_up_tokenization_spaces=False)
        final = SpokenReply()
        final.feed(decoded, "stop")
        require(decoded.strip() == text and any(c.isalpha() for c in text) and not final.incomplete,
                "changed_native_text")
        parts = native_sentences(text)
        require(parts and (not natural or len(parts) > 1 and parts[0] == natural.sentence == _head(text)),
                "changed_head")
        return boundary.choose("accepted", parts, natural)
    finally:
        detector.cancel()
        boundary.reader.cancel()


class Delivery(Revocation):
    def __init__(self):
        super().__init__()
        self.approved = ()
        self.count = 0
        self.drained = None

    def authorize(self, pieces):
        with self._lock:
            require(not self.approved and pieces and self._used, "repeated_approval")
            self.approved = tuple(pieces)

    def _drain(self):
        work = super()._drain()
        self.drained = work
        return work

    def _release(self, work, chunk, queue):
        with self._lock:
            if not self._live or work.aborted.is_set():
                return False
            require(work is self.drained and work.released is None and work.discard is None
                    and self._pending is None and self.count == len(queue) < len(self.approved)
                    and work.text == self.approved[self.count], "unauthorized_release")
            queue.append(chunk)
            work.released = perf_counter_ns()
            self.count += 1
            self.drained = None
            return True


class ClauseRequest(_Request):
    def __init__(self, session, mode, turn):
        require(mode == "preview" and isinstance(turn, Delivery), "private_mode")
        super().__init__(session, mode, turn)
        self.boundary = Boundary(session.agent.vocab)
        self.choice = None
        self.natural_marker_ns = None

    def _submit(self, text, preview=False):
        if preview:
            require(self.natural_marker_ns is None, "duplicate_natural_head")
            self.natural_marker_ns = perf_counter_ns() - self.start
        if preview and self.boundary.prefix:
            require(self.proposal is not None and self.proposal.sentence == text, "duplicate_prefix")
            return False
        return super()._submit(text, preview)

    def _events(self, stream):
        events = super()._events(stream)
        try:
            for event in events:
                if event.finish_reason is None and not self.repeats and self.turn._current():
                    offer = self.boundary.observe(int(event.token_id), self.proposal)
                    if offer:
                        super()._submit(offer.sentence, preview=True)
                yield event
        finally:
            events.close()
            self.boundary.reader.cancel()

    def _decode(self, prompt, code):
        status = super()._decode(prompt, code)
        self.choice = self.boundary.choose(status, self.sentences, self.proposal)
        if status == "accepted" and self.choice.prefix:
            if self.choice.route == "clause":
                require(self.split and len(self.works) == 1, "missing_private_work")
                self.sentences = self.choice.pieces
                self.proposal = self.choice.prefix
            else:
                self.turn._discard()
                rejected = self.turn._drain()
                require(rejected is not None and rejected.aborted.is_set() and rejected.released is None,
                        "discard_private_before_fallback")
                self.proposal = None
        return status

    def _deliver(self):
        self.turn.authorize(self.sentences if self.split else (self.text,))
        return super()._deliver()

    def note(self):
        require(self.choice is not None, "missing_decision")
        return self.choice.note()
