from collections.abc import Sequence
from typing import NamedTuple


VOCAB = 248320
PAD = 248044
RESERVED_START = PAD
STOPS = (248046, PAD)
LIMIT = 40
START, SLOT, END = 248070, 248076, 248071
BAND = (START, *([SLOT] * 8), END)
WIDTHS = (3, 2)


class Lookup:
    def __init__(self, prompt: Sequence[int]):
        self._followers: dict[tuple[int, ...], int] = {}
        self._tail: tuple[int, ...] = ()
        for token in prompt:
            self.observe(token)
        self._tail = ()

    def observe(self, token: int) -> None:
        if token >= RESERVED_START:
            self._tail = ()
            return
        for width in WIDTHS:
            if len(self._tail) >= width:
                self._followers[self._tail[-width:]] = token
        self._tail = (*self._tail, token)[-WIDTHS[0] :]

    def propose(self) -> int | None:
        for width in WIDTHS:
            if len(self._tail) >= width:
                candidate = self._followers.get(self._tail[-width:])
                if candidate is not None:
                    return candidate
        return None


class Counts(NamedTuple):
    post_first: int
    attempts: int
    bonuses: int
    stop_rejections: int
    bonus_stops: int

    def saved_fraction(self, verify_ratio: float) -> float | None:
        if not self.post_first:
            return None
        return (self.bonuses - self.attempts * (verify_ratio - 1)) / self.post_first

    def report(self) -> dict:
        return {
            **self._asdict(),
            "single_calls": self.post_first - self.attempts - self.bonuses,
            "extra_head_rows": self.attempts - self.bonuses,
            "hit_rate": self.bonuses / self.attempts if self.attempts else None,
            "break_even_ratio": 1 + self.bonuses / self.attempts if self.attempts else None,
            "saved_fraction": {
                str(ratio): self.saved_fraction(ratio) for ratio in (1.0, 1.25, 1.5)
            },
        }


def _valid_ids(values: Sequence[int]) -> bool:
    return isinstance(values, (list, tuple)) and bool(values) and all(
        type(t) is int and 0 <= t < VOCAB for t in values
    )


def screen(prompt_ids: Sequence[int], tokens: Sequence[int], *, limited: bool) -> Counts:
    if not _valid_ids(prompt_ids) or PAD in prompt_ids:
        raise ValueError("Expected unpadded prompt IDs")
    if prompt_ids.count(START) != 1 or prompt_ids.count(SLOT) != 8 or prompt_ids.count(END) != 1:
        raise ValueError("Expected one eight-slot prompt")
    start = prompt_ids.index(START)
    if tuple(prompt_ids[start : start + len(BAND)]) != BAND:
        raise ValueError("Interrupted audio span")
    if (
        not _valid_ids(tokens)
        or len(tokens) > LIMIT
        or any(t in STOPS for t in tokens[:-1])
        or type(limited) is not bool
        or limited != (tokens[-1] not in STOPS)
        or (limited and len(tokens) != LIMIT)
    ):
        raise ValueError("Expected a complete greedy trace including its stop or cap")

    lookup = Lookup(prompt_ids)
    lookup.observe(tokens[0])
    cursor = 1
    attempts = bonuses = stop_rejections = bonus_stops = 0
    while cursor < len(tokens):
        draft = lookup.propose() if cursor + 2 <= LIMIT else None
        actual = tokens[cursor]
        lookup.observe(actual)
        cursor += 1
        if draft is None:
            continue
        attempts += 1
        if draft != actual:
            stop_rejections += actual in STOPS
            continue
        bonus = tokens[cursor]
        lookup.observe(bonus)
        cursor += 1
        bonuses += 1
        bonus_stops += bonus in STOPS
    return Counts(len(tokens) - 1, attempts, bonuses, stop_rejections, bonus_stops)
