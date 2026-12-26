from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal

SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()
COUNTS = {word: n for n, word in enumerate(SMALL)}
COUNTS.update({word: n * 10 for n, word in enumerate(TENS)})
UNITS = {
    "min": "minute minutes min mins",
    "hour": "hour hours hr hrs",
    "sec": "second seconds sec secs",
    "km": "kilometer kilometers kilometre kilometres km kms",
    "m": "meter meters metre metres m",
    "dollar": "dollar dollars buck bucks",
    "ticket": "ticket tickets",
    "box": "box boxes",
    "mug": "mug mugs",
    "day": "day days",
}
UNIT = {word: key for key, forms in UNITS.items() for word in forms.split()}
RELATIONS = {
    "at least": "ge", "no less than": "ge", "greater than or equal to": "ge",
    "more than": "gt", "greater than": "gt", "longer than": "gt", "bigger than": "gt",
    "at most": "le", "no more than": "le", "less than or equal to": "le",
    "less than": "lt", "shorter than": "lt", "fewer than": "lt",
    "equal to": "eq", "equal": "eq", "equals": "eq", "before": "before", "after": "after",
    "be early": "early", "enough": "enough", "fit": "fit", "spend": "spend",
    "plus": "plus", "minus": "minus", "times": "times", "sorry": "correction", "rather": "correction",
    "multiplied by": "times", "divided by": "divide", "negative": "minus", "each": "each",
    "not": "not", "don't": "not", "never": "not", "without": "without", "isn't": "not",
    "can't": "not", "cannot": "not", "doesn't": "not", "won't": "not",
    "same day": "same_day", "next day": "next_day", "tomorrow": "next_day", "yesterday": "previous_day",
}
SIGN = re.compile(r"\b(?:" + "|".join(sorted(RELATIONS, key=len, reverse=True)) + r")\b")
WRITTEN = re.compile(
    r"\b(?:(?P<hour>\d{1,2}):(?P<minute>\d{2})(?:\s*(?P<period>[ap]m)\b)?"
    r"|(?P<integer>\d+)(?:\.(?P<fraction>\d+))?|(?P<km>km))\b", re.I,
)
TOKEN = re.compile(r"\d{1,2}:\d{2}|\d*\.\d+|\d+|[a-z]+(?:'[a-z]+)?|[$+*=]")
TIME_CONTEXT = {"at", "my", "before", "after", "from", "to", "until", "between", "and", "sorry", "it's", "is", "getting"}
NUMBER_WORDS = set(COUNTS) | {"hundred", "thousand", "point", "oh", "half", "quarter", "noon"}
FACT_WORDS = set(UNIT) | {token for phrase in RELATIONS for token in phrase.split()} | {"am", "pm", "o'clock"}


def integer_words(n):
    if not 0 <= n < 1000000:
        raise ValueError("Expected a nonnegative number below one million")
    if n < 20:
        return SMALL[n]
    if n < 100:
        return TENS[n // 10] + ("-" + SMALL[n % 10] if n % 10 else "")
    divisor, unit = (100, "hundred") if n < 1000 else (1000, "thousand")
    count, remainder = divmod(n, divisor)
    return integer_words(count) + " " + unit + (" " + integer_words(remainder) if remainder else "")


def expand(text, *, clock24=False):
    version = "version " in text.lower()

    def spell(match):
        if match["km"]:
            return "kilometers"
        if match["hour"]:
            hour, minute = int(match["hour"]), int(match["minute"])
            period = match["period"]
            if minute >= 60 or hour >= 24 or (period and not 1 <= hour <= 12):
                raise ValueError("Invalid clock")
            if not period and (clock24 or hour > 12 or match["hour"].startswith("0")):
                period = "am" if hour < 12 else "pm"
            result = integer_words(hour % 12 or 12)
            if minute:
                result += (" oh " if minute < 10 else " ") + integer_words(minute)
            if period:
                result += " " + " ".join(period.upper())
            elif not minute:
                result += " o'clock"
            return result
        result = integer_words(int(match["integer"]))
        if fraction := match["fraction"]:
            tail = integer_words(int(fraction)) if version else " ".join(SMALL[int(n)] for n in fraction)
            result += " point " + tail
        return result

    return WRITTEN.sub(spell, text)


def lex(text):
    text = text.lower().replace("’", "'")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"(?<![a-z])([ap])\.?\s*m\b\.?", r" \1m ", text)
    text = text.replace("o’clock", "o'clock").replace(" o clock", " o'clock")
    text = re.sub(r"(?<![a-z])[-−](?=\.?\d)", " minus ", text)
    text = text.replace("+", " plus ").replace("*", " times ").replace("=", " equals ")
    return TOKEN.findall(text)


def _integer(words, i):
    word = words[i]
    if word.isdigit() and len(word) <= 9:
        return int(word), i + 1
    if word not in COUNTS:
        return None, i
    n = COUNTS[word]
    i += 1
    if n >= 20 and 1 <= COUNTS.get(words[i], 0) <= 9:
        n += COUNTS[words[i]]
        i += 1
    for scale, label in ((100, "hundred"), (1000, "thousand")):
        if words[i] != label:
            continue
        n *= scale
        i += 1
        remainder, end = _integer(words, i + int(words[i] == "and"))
        if remainder is not None and 0 < remainder < scale:
            n += remainder
            i = end
    return n, i


def _clock(hour, minute, period, explicit):
    if not 0 <= hour < 24 or not 0 <= minute < 60 or (period and not 1 <= hour <= 12):
        return f"invalid:{hour}:{minute}{period}"
    if period:
        hour = hour % 12 + 12 * int(period == "pm")
    kind = "clock" if explicit or period or hour == 0 or hour > 12 else "time"
    return f"{kind}:{hour:02}:{minute:02}"


def _spoken_time(words, start, hour, end):
    if hour > 23:
        return None
    i = end
    minute = 0
    if words[i] == "o'clock":
        i += 1
    elif words[i] not in ("am", "pm"):
        oh = words[i] in ("oh", "zero")
        minute, i = _integer(words, i + int(oh))
        if minute is None or minute >= 60 or (minute < 10 and not oh):
            return None
        if words[i] not in ("am", "pm") and (not start or words[start - 1] not in TIME_CONTEXT):
            return None
    period = words[i] if words[i] in ("am", "pm") else ""
    return _clock(hour, minute, period, False), i + bool(period)


def _number(words, index, clock24, version):
    first = words[index]
    if first == "one" and index and words[index - 1] in ("next", "which"):
        return None
    if first == "noon":
        return "clock:12:00", index + 1
    if ":" in first:
        hour, minute = map(int, first.split(":"))
        period = words[index + 1] if words[index + 1] in ("am", "pm") else ""
        return _clock(hour, minute, period, clock24 or first.startswith("0")), index + 1 + bool(period)
    dollars = first == "$"
    j = index + int(dollars)
    if words[j] == "half" and words[j + 1] in ("a", "an"):
        value, end = "0.5", j + 2
    elif "." in words[j]:
        value, end = words[j], j + 1
    else:
        n, end = _integer(words, j)
        if n is None:
            return None
        if clock := _spoken_time(words, j, n, end):
            return clock
        value = str(n)
        if words[end] == "point":
            digits = ""
            i = end + 1
            while words[i] in COUNTS or words[i].isdigit() or words[i] == "oh":
                digits += str(COUNTS.get(words[i], 0 if words[i] == "oh" else words[i]))
                i += 1
            if digits:
                value += "." + digits
                end = i
    if version and "." in value:
        return "version:" + value, end
    unit = UNIT.get(words[end], "dollar" if dollars else "n")
    if words[end] in UNIT:
        end += 1
    return unit + ":" + format(Decimal(value).normalize(), "f"), end


@dataclass(frozen=True)
class Facts:
    slots: tuple[str, ...]
    signals: tuple[str, ...]
    words: tuple[str, ...]


def parse(text, *, clock24=False):
    words = lex(text) + [""] * 5
    version = "version" in words
    inputs, normalized = [], []
    i = 0
    while words[i]:
        number = _number(words, i, clock24, version)
        if number is None:
            normalized.append(words[i])
            i += 1
        else:
            slot, i = number
            normalized.append(slot)
            inputs.append(slot)
    signals = tuple(RELATIONS[m] for m in SIGN.findall(" ".join(normalized)))
    return Facts(tuple(inputs), signals, tuple(normalized))


def compare_facts(reference, heard):
    def numeric(items):
        return tuple(slot.split(":", 1)[1] for slot in items)

    a, b = reference.slots, heard.slots
    x, y = numeric(a), numeric(b)
    ordered = a == b
    signals = reference.signals == heard.signals
    return dict(
        strict=ordered and signals, ordered=ordered, signals=signals, values=x == y,
        swap=(x != y and Counter(x) == Counter(y)) or (not ordered and Counter(a) == Counter(b)),
    )
