from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction


class Unsupported(ValueError):
    pass


_SYMBOLS = frozenset(["mm", "cm", "km", "mL", "ml", "cL", "cl", "dL", "dl", "L", "l", "mg", "g", "kg", "ms"])
_SYMBOL = re.compile(
    r"(?<![a-z])(?:" + "|".join(sorted({s.lower() for s in _SYMBOLS})) + r")(?![a-z])",
    re.IGNORECASE | re.ASCII,
)
_FACTORIAL = re.compile(r"(?<![\d.])[0-9]+\s*!")


def normalized_text(text: str, limit: int = 512) -> str:
    if not isinstance(text, str) or not 1 <= len(text) <= limit:
        raise Unsupported("input")
    if "!" in text and _FACTORIAL.search(text):
        raise Unsupported("possible_factorial")
    if not text.islower() and any(m[0] not in _SYMBOLS for m in _SYMBOL.finditer(text)):
        raise Unsupported("symbol_case")
    return text.lower().replace("’", "'")


@dataclass(frozen=True)
class Unit:
    domain: str
    scale: Fraction
    singular: str
    plural: str


_UNITS: dict[str, Unit] = {}


def _register(domain: str, scale: int | str, *forms: str) -> Unit:
    unit = Unit(domain, Fraction(scale), forms[0], forms[1])
    _UNITS.update(dict.fromkeys(forms, unit))
    return unit


NUMBER = Unit("arithmetic", Fraction(1), "", "")
SECOND = _register("duration", 1, "second", "seconds", "sec", "secs")
MINUTE = _register("duration", 60, "minute", "minutes", "min", "mins")
HOUR = _register("duration", 3600, "hour", "hours", "hr", "hrs")
CENT = _register("money", 1, "cent", "cents", "¢")
DOLLAR = _register("money", 100, "dollar", "dollars", "buck", "bucks")
INCH = _register("length", "25.4", "inch", "inches")
FOOT = _register("length", "304.8", "foot", "feet", "ft")
_register("length", "914.4", "yard", "yards", "yd")
_register("length", 1609344, "mile", "miles")
_register("length", 1, "millimeter", "millimeters", "millimetre", "millimetres", "mm")
_register("length", 10, "centimeter", "centimeters", "centimetre", "centimetres", "cm")
_register("length", 1000, "meter", "meters", "metre", "metres")
_register("length", 1000000, "kilometer", "kilometers", "kilometre", "kilometres", "km")
_register("volume", 1, "milliliter", "milliliters", "millilitre", "millilitres", "ml")
_register("volume", 1000, "liter", "liters", "litre", "litres", "l")
_register("mass", 1, "gram", "grams", "g")
_register("mass", 1000, "kilogram", "kilograms", "kg", "kilo", "kilos")

_SMALL = {
    word: n
    for n, word in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
        ]
    )
}
_TENS = {
    word: 10 * n
    for n, word in enumerate(
        ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"],
        2,
    )
}
_COMPOUND = {HOUR: MINUTE, MINUTE: SECOND, FOOT: INCH, DOLLAR: CENT}
_DECIMAL = re.compile(r"(?:0|[1-9][0-9]{0,5})(?:\.[0-9]{1,4})?")
_SUFFIX = re.compile(r"(?<=[0-9])(?=(?:am|pm|" + "|".join(_UNITS) + r")\b)")
_HYPHEN = re.compile(
    r"\b(" + "|".join(_TENS) + r")-(?=one\b|two\b|three\b|four\b|five\b|six\b|seven\b|eight\b|nine\b)"
)


class Words:
    def __init__(self, text: str):
        text = normalized_text(text)
        if "/" in text:
            raise Unsupported
        text = text.replace("×", "*").replace("÷", "/")
        text = re.sub(r"(?<![a-z])([ap])\.m\.(?=\s|$|[,?])", r"\1m", text)
        text = _SUFFIX.sub(" ", text)
        text = _HYPHEN.sub(r"\1 ", text)
        text = re.sub(r"(?<=[0-9])-(?=minute\b|hour\b|second\b)", " ", text)
        text = re.sub(r"([+$*/%¢])", r" \1 ", text)
        text = re.sub(r"([,.?!])(?=\s|$)", r" \1 ", text)
        self.tokens = text.split()
        self.index = 0

    @property
    def first(self) -> str:
        return self.tokens[self.index] if self.index < len(self.tokens) else ""

    @property
    def following(self) -> str:
        return self.tokens[self.index + 1] if self.index + 1 < len(self.tokens) else ""

    def take(self, *phrases: str) -> str:
        current = self.first
        if not current:
            return ""
        prefix = current + " "
        for phrase in phrases:
            if current == phrase:
                self.index += 1
                return phrase
            if not phrase.startswith(prefix):
                continue
            words = phrase.split()
            end = self.index + len(words)
            if self.tokens[self.index : end] == words:
                self.index = end
                return phrase
        return ""

    def need(self, *phrases: str) -> str:
        phrase = self.take(*phrases)
        if not phrase:
            raise Unsupported
        return phrase

    def word(self) -> str:
        word = self.first
        if not word:
            raise Unsupported
        self.index += 1
        return word

    def unit(self) -> Unit:
        unit = _UNITS.get(self.word())
        if not unit:
            raise Unsupported
        return unit

    def _below_hundred(self) -> int:
        word = self.word()
        if word in _SMALL:
            return _SMALL[word]
        if word not in _TENS:
            raise Unsupported
        ones = _SMALL.get(self.first, 0)
        if 0 < ones < 10:
            self.index += 1
            return _TENS[word] + ones
        return _TENS[word]

    def _below_thousand(self) -> int:
        if self.take("a hundred"):
            n = 100
        else:
            n = self._below_hundred()
            if not 0 < n < 10 or not self.take("hundred"):
                return n
            n *= 100
        if self.take("and") or self.first in _SMALL or self.first in _TENS:
            remainder = self._below_hundred()
            if not remainder:
                raise Unsupported
            n += remainder
        return n

    def number(self) -> Fraction:
        if _DECIMAL.fullmatch(self.first):
            return Fraction(self.word())
        n = self._below_thousand()
        if n and self.take("thousand"):
            n *= 1000
            if self.take("and") or self.first in _SMALL or self.first in _TENS:
                remainder = self._below_thousand()
                if not remainder:
                    raise Unsupported
                n += remainder
        if self.take("point"):
            digits = ""
            while self.first in _SMALL and _SMALL[self.first] < 10:
                digits += str(_SMALL[self.word()])
            if not 1 <= len(digits) <= 4:
                raise Unsupported
            return Fraction(f"{n}.{digits}")
        return Fraction(n)

    def quantity(self) -> Quantity:
        if self.take("$"):
            return Quantity(self.number(), DOLLAR)
        if self.take("half an", "half a", "one half of a", "one half of an"):
            return Quantity(Fraction(1, 2), self.unit())
        if self.take("a quarter of an", "a quarter of a", "a quarter"):
            return Quantity(Fraction(1, 4), self.unit())
        start = self.index
        if self.first in ("an", "a") and self.following != "hundred":
            self.word()
            n = Fraction(1)
            unit = self.unit()
        else:
            n = self.number()
            if self.take("and a half"):
                n += Fraction(1, 2)
            unit = self.unit() if self.first in _UNITS else NUMBER
        simple = (
            n.denominator == 1
            and "." not in self.tokens[start]
            and "point" not in self.tokens[start : self.index]
        )
        if simple and unit != NUMBER and self.take("and a half"):
            return Quantity(n + Fraction(1, 2), unit)
        if simple and unit in _COMPOUND:
            index = self.index
            self.take("and")
            try:
                small = self.number()
            except Unsupported:
                small = None
            if small is not None and _UNITS.get(self.first) == _COMPOUND[unit]:
                part = small * self.unit().scale / unit.scale
                if part >= 1 or small.denominator != 1:
                    raise Unsupported
                return Quantity(n + part, unit)
            self.index = index
        return Quantity(n, unit)


@dataclass(frozen=True)
class Quantity:
    value: Fraction
    unit: Unit = NUMBER

    def in_unit(self, unit: Unit) -> Fraction:
        if self.unit.domain != unit.domain or (self.unit.domain == "count" and self.unit != unit):
            raise Unsupported
        return self.value * self.unit.scale / unit.scale

    def spoken(self) -> str:
        scaled = abs(self.value) * 10000
        if scaled.denominator != 1 or abs(self.value) > 999999:
            raise Unsupported
        whole, fraction = divmod(int(scaled), 10000)
        digits = f"{whole}.{fraction:04d}".rstrip("0").rstrip(".")
        name = self.unit.singular if abs(self.value) == 1 else self.unit.plural
        return f"{'minus ' if self.value < 0 else ''}{digits} {name}".strip()
