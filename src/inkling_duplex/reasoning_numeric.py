from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from .reasoning import ReasoningPlan
from .reasoning_program import Program, require
from .reasoning_quantity import _UNITS, NUMBER, Quantity, Unit, Unsupported, Words

_MEASURES = {key: u for key, u in _UNITS.items() if u.domain != "money"}


def _measure(domain, scale, singular, plural, *aliases):
    unit = Unit(domain, Fraction(scale), singular, plural)
    _MEASURES.update(dict.fromkeys((singular.lower(), plural.lower(), *aliases), unit))
    return unit


_measure("duration", 86400, "day", "days")
_measure("duration", 604800, "week", "weeks")
_measure("duration", "0.001", "millisecond", "milliseconds", "ms")
_measure("length", 1852000, "nautical mile", "nautical miles")
_measure("mass", "0.001", "milligram", "milligrams", "mg")
_POUND = Fraction("453.59237")
_measure("mass", _POUND, "pound", "pounds", "lb", "lbs")
_measure("mass", _POUND / 16, "ounce", "ounces", "oz")
_measure("mass", 1000000, "tonne", "tonnes", "metric ton", "metric tons")
_measure("volume", 10, "centiliter", "centiliters", "centilitre", "centilitres", "cl")
_measure("volume", 100, "deciliter", "deciliters", "decilitre", "decilitres", "dl")
_C = _measure(
    "temperature",
    1,
    "degree Celsius",
    "degrees Celsius",
    "celsius",
    "centigrade",
    "degrees c",
    "degree c",
    "° c",
)
_F = _measure(
    "temperature",
    Fraction(5, 9),
    "degree Fahrenheit",
    "degrees Fahrenheit",
    "fahrenheit",
    "degrees f",
    "degree f",
    "° f",
)
_K = _measure("temperature", 1, "kelvin", "kelvins")
_ORIGIN = {_F: Fraction(32), _C: Fraction(0), _K: Fraction("273.15")}
_VOLUME_SYSTEMS = {"US": Fraction("3785.411784"), "imperial": Fraction("4546.09")}
for _name, _division in (("gallon", 1), ("quart", 4), ("pint", 8), ("fluid ounce", 0)):
    _measure("ambiguous_volume", 1, _name, _name + "s")
    for _system, _milliliters in _VOLUME_SYSTEMS.items():
        _size = _milliliters / (_division or (128 if _system == "US" else 160))
        _measure("volume", _size, f"{_system} {_name}", f"{_system} {_name}s")

_INFIX = {
    "add": ("plus", "+"),
    "subtract": ("minus", "-"),
    "multiply": ("multiplied by", "times", "*", "x"),
    "divide": ("divided by", "over", "/"),
    "percent": ("percent of", "% of"),
}
_VERBS = {"add": ("and", "to"), "multiply": ("by", "and"), "subtract": ("from",), "divide": ("by",)}
_LITERAL = {
    "add": "plus",
    "subtract": "minus",
    "multiply": "times",
    "divide": "divided by",
    "percent": "percent of",
}
_PARTS = {
    ("a", "half"): Fraction(1, 2),
    ("one", "half"): Fraction(1, 2),
    ("half",): Fraction(1, 2),
    ("a", "quarter"): Fraction(1, 4),
    ("one", "quarter"): Fraction(1, 4),
    ("three", "quarters"): Fraction(3, 4),
}
_HYPHEN = re.compile(
    r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)-(?=one\b|two\b|three\b|four\b|five\b|six\b|seven\b|eight\b|nine\b)"
)
_TOKENS = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+(?:\.[0-9]+)?|\.[0-9]+|[-+*/%!?.,°]")
_TRANSLATE = str.maketrans({"×": "*", "÷": "/", "−": "-", "’": "'"})
_NUMERIC = re.compile(r"(?:0|[1-9][0-9]{0,5})(?:\.[0-9]{1,4})?|\.[0-9]{1,4}")


def _words(text):
    require(isinstance(text, str) and 1 <= len(text) <= 320, "input")
    s = _HYPHEN.sub(r"\1 ", text.lower().translate(_TRANSLATE)).strip()
    require(not re.search(r"\w-|-\s*-|[0-9]\.[0-9]+\.", s.rstrip(".?!")), "ambiguous_dash_or_decimal")
    ts = _TOKENS.findall(s)
    require(1 <= len(ts) <= 56 and "".join(ts) == "".join(s.split()), "unread_token")
    w = Words("numeric")
    w.tokens = ts
    if w.take("okay", "hey", "um", "uh", "quick question"):
        w.take(",")
    w.take("please")
    if w.take("can you", "could you", "would you", "will you"):
        w.take("please")
        w.take("tell me")
    elif w.take("tell me"):
        w.take("please")
    return w


def _magnitude(w):
    if _NUMERIC.fullmatch(w.first):
        n = Fraction(w.word())
    elif w.first == "point":
        w.tokens.insert(w.index, "zero")
        n = w.number()
    else:
        n = w.number()
    for suffix, part in _PARTS.items():
        if w.take("and " + " ".join(suffix)):
            require(n.denominator == 1, "mixed_fraction")
            n += part
            break
    require(0 <= n <= 999999, "bounds")
    return n


def _unit(w):
    for n in (3, 2, 1):
        key = " ".join(w.tokens[w.index : w.index + n])
        if key in _MEASURES and w.index + n <= len(w.tokens):
            w.index += n
            return _MEASURES[key]
    return NUMBER


def _operand(w):
    sign = -1 if w.take("negative", "minus", "-") else 1
    part = next((part for words, part in _PARTS.items() if w.take(" ".join(words))), None)
    if part:
        article = w.take("of an", "of a", "a", "an")
        u = _unit(w)
        require(not article or u != NUMBER, "missing_unit")
        return Quantity(sign * part, u)
    elif w.first in ("a", "an") and w.following != "hundred":
        w.word()
        u = _unit(w)
        require(u != NUMBER, "missing_unit")
        return Quantity(Fraction(sign), u)
    else:
        n = _magnitude(w)
    return Quantity(sign * n, _unit(w))


def _convert(q, target):
    require(q.unit != NUMBER and target != NUMBER and q.unit != target, "missing_conversion")
    if q.unit.domain == "temperature" and target.domain == "temperature":
        celsius = (q.value - _ORIGIN[q.unit]) * q.unit.scale
        require(celsius >= -_ORIGIN[_K], "below_absolute_zero")
        return Quantity(celsius / target.scale + _ORIGIN[target], target)
    if "ambiguous_volume" in {q.unit.domain, target.domain}:
        require({q.unit.domain, target.domain} <= {"volume", "ambiguous_volume"}, "unit_mismatch")
        raise Unsupported("volume_system")
    return Quantity(q.in_unit(target), target)


def _spoken(q):
    rounded = round(q.value, 4)
    require(abs(rounded - q.value) <= abs(q.value) / 1000, "rounding")
    return ("about " if rounded != q.value else "") + Quantity(rounded, q.unit).spoken()


@dataclass(frozen=True)
class Calculation:
    operation: str
    first: Quantity
    second: Quantity | None = None
    target: Unit | None = None

    def result(self):
        if self.operation == "convert":
            require(self.target and self.second is None, "target")
            return _convert(self.first, self.target)
        require(self.operation in _INFIX and self.second and self.target is None, "operation")
        a, b = self.first, self.second
        require(not {a.unit.domain, b.unit.domain} & {"temperature", "ambiguous_volume"}, "arithmetic_units")
        return Program((a, b), (0, 1, self.operation)).run().evidence

    def response(self):
        q = self.result()
        subject = self.first.spoken().replace("minus ", "Minus ", 1)
        if self.second:
            second = self.second.spoken().replace("minus ", "negative ", 1)
            subject += f" {_LITERAL[self.operation]} {second}"
        return ReasoningPlan("answer", f"{subject} is {_spoken(q)}.", q.unit.domain)


def _request(w):
    if w.take("how many", "how much"):
        if not w.take("is"):
            target = _unit(w)
            require(target != NUMBER, "requested_unit")
            w.need("are there in", "are in", "is in", "in", "is", "are", "do i get from")
            return Calculation("convert", _operand(w), target=target)
    elif verb := w.take(*_VERBS):
        left = _operand(w)
        w.need(*_VERBS[verb])
        right = _operand(w)
        if verb == "subtract":
            left, right = right, left
        return Calculation(verb, left, right)
    elif w.take("convert", "express"):
        first = _operand(w)
        w.need("in", "into", "to", "as")
        return Calculation("convert", first, target=_unit(w))
    else:
        w.need("what's", "what is", "what are", "whats", "compute", "calculate", "evaluate")
    first = _operand(w)
    if w.take("in", "as", "converted to"):
        return Calculation("convert", first, target=_unit(w))
    for op, phrases in _INFIX.items():
        if w.take(*phrases):
            require(w.first not in {"-", "minus"} or op not in {"add", "subtract"}, "ambiguous_repair")
            return Calculation(op, first, _operand(w))
    raise Unsupported("missing_operator")


def parse_numeric(text: str) -> Calculation:
    words = _words(text)
    request = _request(words)
    if words.take(","):
        words.need("please")
    else:
        words.take("please")
    words.take(".", "?", "!")
    require(not words.first, "trailing_text")
    return request


def plan_numeric(
    text: str,
    *,
    history: Sequence[str] = (),
    final: bool = True,
    uncertain: bool = False,
    alternatives: Sequence[str] = (),
) -> ReasoningPlan | None:
    if history or not final or len(alternatives) > 8:
        return None
    try:
        request = parse_numeric(text)
        for alt in alternatives:
            uncertain |= parse_numeric(alt) != request
        try:
            reply = request.response()
        except Unsupported as e:
            if str(e) == "volume_system" and not uncertain:
                return ReasoningPlan("clarify", "Do you mean US or imperial units?", "volume")
            raise
        if uncertain:
            return ReasoningPlan("clarify", "Could you repeat the calculation?", reply.domain)
        return reply
    except Unsupported:
        return None
