from __future__ import annotations

from dataclasses import dataclass

from adaptive_s2s.textutil import tokens
from adaptive_s2s.tts import SENTENCE_GAP

from .spoken_reply import SpokenReply


CAP = 192


def native_sentences(text: str) -> tuple[str, ...]:
    return tuple(s for s in SENTENCE_GAP.split(text.strip()) if tokens(s))


def _head(snapshot: str) -> str | None:
    if "\ufffd" in snapshot:
        return None
    parts = SENTENCE_GAP.split(snapshot.strip(), maxsplit=1)
    if len(parts) != 2 or not tokens(parts[0]) or not tokens(parts[1]):
        return None
    try:
        released = SpokenReply().feed(snapshot)
    except ValueError:
        return None
    target = parts[0].split()
    words = []
    for phrase in released:
        words.extend(phrase.split())
        if len(words) >= len(target):
            return parts[0] if words == target else None
    return None


@dataclass(frozen=True, slots=True)
class Proposal:
    sentence: str
    after_ids: int


class FirstSentence:
    def __init__(self, vocab):
        self._vocab = vocab
        self._special = frozenset(vocab.all_special_ids)
        self._ids = []
        self._trigrams = set()
        self._closed = False

    def observe(self, token: int) -> Proposal | None:
        if self._closed:
            return None
        if len(self._ids) >= CAP - 1 or not 0 <= token < 248044 or token in self._special:
            self.cancel()
            return None
        self._ids.append(token)
        if len(self._ids) >= 3:
            triple = tuple(self._ids[-3:])
            if triple in self._trigrams:
                self.cancel()
                return None
            self._trigrams.add(triple)
        snapshot = self._vocab.decode(
            list(self._ids), skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        sentence = _head(snapshot)
        if sentence is None:
            return None
        offer = Proposal(sentence, len(self._ids))
        self.cancel()
        return offer

    def cancel(self):
        self._closed = True
        self._ids.clear()
        self._trigrams.clear()
