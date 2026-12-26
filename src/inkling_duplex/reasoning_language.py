from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

from .reasoning_clock import Clock, clock
from .reasoning_program import Fact, Program, require
from .reasoning_quantity import NUMBER, Quantity, Unit, Words


def vocabulary(text: str) -> frozenset[str]:
    return frozenset(text.split())


Token = int | str
_RELATIONS = {
    "ge": (
        "greater than or equal to",
        "more than or equal to",
        "at least",
        "no less than",
        "or more",
        "or greater",
    ),
    "le": ("less than or equal to", "at most", "no more than", "or fewer", "or less"),
    "gt": ("greater than", "more than", "bigger than", "higher than", "larger than", "above", "over"),
    "lt": ("less than", "fewer than", "smaller than", "lower than", "below", "under"),
    "eq": (
        "equal to",
        "equal",
        "equals",
        "the same as",
        "come to exactly",
        "come to",
        "comes to",
        "add up to",
        "exactly",
    ),
}
_DIMENSIONS = {
    "higher than": ("gt", ("money", "arithmetic")),
    "lower than": ("lt", ("money", "arithmetic")),
    "heavier than": ("gt", ("mass",)),
    "lighter than": ("lt", ("mass",)),
    "longer than": ("gt", ("duration", "length")),
    "shorter than": ("lt", ("duration", "length")),
    "as long as": ("eq", ("duration", "length")),
    "farther than": ("gt", ("length",)),
    "further than": ("gt", ("length",)),
}
_COMPARISONS = {phrase: (op, ()) for op, phrases in _RELATIONS.items() for phrase in phrases} | _DIMENSIONS
_ORDERED: dict[str, list[str]] = {}
for _phrase in sorted(_COMPARISONS, key=len, reverse=True):
    _ORDERED.setdefault(_phrase.split()[0], []).append(_phrase)
_GROUPED = re.compile(r"(?<![\w.,])([1-9]\d{0,2}),(\d{3})(?=\b)(?!,\d)")
_REQUEST = re.compile(
    r"(?i)\s*(?P<format>just |answer only |start (?:your answer )?with )?yes or no(?P<only> only)?[.?]?\s*$"
)
_BLOCKED = re.compile(
    r"\b(?:not|never|except|unless|forget|repeat|actually|correction|sorry|instead|maybe|other|ignore|wrong|rather|stop|wait|"
    r"about|around|almost|usually|typically|roughly|approximately|estimate|think|suppose|possible|probably|"
    r"cancel|late|delay|early today|depending|minus tax|plus tax|including|excluding|set an|book a|tell them|"
    r"translate|write|read|explain|echo|should|safe|unsafe|worried|scared|anxious|seems|might|while|"
    r"same time|at once|simultaneously|before tax|tax|fees|traffic|time zone|daylight|yesterday|tomorrow|no|or)\b|n't\b"
)
_GRAMMAR = re.compile(
    r"(?:no (?:less|more) than|(?:less|greater|more) than or equal to|or (?:less|more|greater|fewer))\b"
)
_NUMBER_WORDS = vocabulary(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy "
    "eighty ninety"
)
_FACT_START = _NUMBER_WORDS | vocabulary("a an half quarter $ minus negative noon midday midnight")
_NUMBER_SIGNAL = re.compile(
    r"\d|\b(?:"
    + "|".join(sorted(_NUMBER_WORDS))
    + r"|hundred|half|quarter|noon|midnight|midday|an? (?:hour|minute|second|dollar|kilo|meter|metre|liter|litre))\b"
)
_COUNT_NOUNS = vocabulary(
    "apple bag banana basket bin bottle book bowl box bulb bundle bus cake can candle car "
    "card carton case chair child class coin cookie crate cup desk egg envelope friend game "
    "gift glass group guest item kid lamp lesson marker marble meal mug napkin notebook pack "
    "packet page pass pen pencil person plate point roll room round row seat session shelf "
    "shift shirt slice slot space spot stamp sticker student table team ticket toy tray tree "
    "trip visit wheel week"
)


def _count_units():
    units = {}
    irregular = {
        "person": "people",
        "child": "children",
        "shelf": "shelves",
        "bus": "buses",
        "pass": "passes",
        "class": "classes",
        "glass": "glasses",
        "box": "boxes",
    }
    for noun in _COUNT_NOUNS:
        plural = irregular.get(noun, noun + "s")
        units[noun] = units[plural] = Unit("count", Fraction(1), noun, plural)
    return units


COUNTS = _count_units()


@dataclass(frozen=True)
class Sentence:
    tokens: tuple[Token, ...]
    facts: tuple[Fact, ...]
    relation: str
    dimensions: tuple[str, ...]
    binary_only: bool

    def check(self, program: Program) -> None:
        require(len(program.facts) == len(self.facts), "operand_count")
        for source, used in zip(self.facts, program.facts, strict=True):
            if source != used:
                require(isinstance(source, Quantity) and isinstance(used, Quantity), "changed_time")
                require(
                    source.value == used.value and source.unit == NUMBER and used.unit.domain == "count",
                    "changed_quantity",
                )
        if self.relation:
            require(self.relation == program.relation, "comparison_direction")
        if self.binary_only:
            require(bool(program.relation), "format")


def _time(words: Words, previous: Token) -> Clock | None:
    if words.take("midnight"):
        return Clock(0, True, False)
    if words.first in ("noon", "midday") or ":" in words.first:
        return clock(words)
    start = words.index
    if words.take("half past", "a quarter past", "quarter past", "a quarter to", "quarter to"):
        amount = 30 if words.tokens[start] == "half" else 15
        direction = words.tokens[words.index - 1]
    elif words.first in _NUMBER_WORDS or words.first.isdigit():
        n = words.number()
        direction = words.take("past", "to") if previous != "from" else ""
        if not direction:
            marked = words.first in ("am", "pm", "o'clock", "oh") or words.tokens[
                words.index : words.index + 2
            ] in (["a", "m"], ["p", "m"])
            spoken = (
                previous
                in (
                    "now",
                    "it's",
                    "is",
                    "at",
                    "by",
                    "before",
                    "after",
                    "until",
                    "between",
                    "and",
                    "from",
                    "to",
                )
                and words.first in _NUMBER_WORDS
            )
            words.index = start
            return clock(words) if marked or spoken else None
        require(0 < n <= 30 and not n % 1, "clock_fraction")
        amount = int(n)
    else:
        return None
    anchor = clock(words)
    require(not anchor.minutes % 60, "clock_fraction")
    result = anchor.minutes + (amount if direction == "past" else -amount)
    require(0 <= result < 1440, "clock_fraction")
    return Clock(result, anchor.explicit, not anchor.explicit)


def _fact(words: Words, previous: Token) -> Fact | None:
    if words.first not in _FACT_START and not words.first[:1].isdigit():
        return None
    if t := _time(words, previous):
        return t
    negative = words.take("negative") or (not isinstance(previous, int) and words.take("minus"))
    if words.first in ("a", "an") and words.following not in (
        "hour",
        "minute",
        "second",
        "hundred",
        "dollar",
        "kilo",
        "kilogram",
        "liter",
        "litre",
        "foot",
        "meter",
        "metre",
    ):
        require(not negative, "sign")
        return None
    if words.first == "half" and words.following not in ("a", "an"):
        return None
    if not negative and words.first in ("quarter", "minus"):
        return None
    q = words.quantity()
    if negative:
        require(q.unit == NUMBER, "signed_unit")
        return Quantity(-q.value)
    if (
        q.unit == NUMBER
        and words.first == "more"
        and words.following in COUNTS
        and previous in ("get", "got", "add", "find", "buy", "receive", "collect")
    ):
        words.word()
    if q.unit == NUMBER and words.first in COUNTS:
        require(not q.value % 1, "partial_item")
        return Quantity(q.value, COUNTS[words.word()])
    return q


def scan(text: str) -> Sentence:
    require(1 <= len(text) <= 512, "length")
    text = text.lower().replace("’", "'").strip()
    require(_NUMBER_SIGNAL.search(text), "no_quantity")
    suffix = _REQUEST.search(text)
    if suffix:
        text = text[: suffix.start()].rstrip(" ,")
    require("?" not in text[:-1] and not any(c in text for c in '"“”<>;!()[]'), "instructions")
    require(not _BLOCKED.search(_GRAMMAR.sub(" ", text)), "ambiguity")
    words = Words(_GROUPED.sub(r"\1\2", text))
    require(len(words.tokens) <= 90, "length")
    words.take("hey", "okay", "uh", "um", "quick question")
    words.take(",")
    words.take("please")
    words.take(
        "can you tell me if",
        "could you tell me if",
        "is it true that",
        "can you tell me",
        "could you tell me",
    )
    tokens, facts = [], []
    relation, dimensions = "", ()
    while words.first:
        choices = _ORDERED.get(words.first)
        if choices and (match := words.take(*choices)):
            require(not relation, "multiple_comparisons")
            relation, dimensions = _COMPARISONS[match]
            tokens.append("@")
        elif (fact := _fact(words, tokens[-1] if tokens else "")) is not None:
            tokens.append(len(facts))
            facts.append(fact)
        else:
            tokens.append(words.word())
    while tokens and tokens[-1] in (".", "?", "please", ","):
        tokens.pop()
    require(bool(facts) and len(facts) <= 10, "quantity_count")
    binary = bool(suffix and (suffix["only"] or suffix["format"] in ("answer only ", "just ")))
    return Sentence(tuple(tokens), tuple(facts), relation, dimensions, binary)
