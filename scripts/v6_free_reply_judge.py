import itertools
import re
import unicodedata
from dataclasses import dataclass
from numbers import Integral

from scripts.v6_free_reply_data import HELD_TOPICS, TRAIN_TOPICS, Key


STOPS = (248046, 248044)
CAP = 48
VOCAB = 248320
_SMALL = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_DIGITS = {word: str(i) for i, word in enumerate(_SMALL[:10])} | {"oh": "0"}
_WORDS = "|".join((*_SMALL, *_TENS, "hundred", "oh", "and"))
_SPOKEN = re.compile(rf"\b(?:{_WORDS})(?:[ -](?:{_WORDS})){{1,4}}\b")
_IDENTIFIER = rf"(?:[1-9][0-9]{{2}}|[1-9] [0-9] [0-9]|{_SPOKEN.pattern})\b"


def _number(raw):
    if raw[0].isdigit():
        return raw.replace(" ", "")
    words = raw.replace("-", " ").split()
    if words[0] not in _SMALL[1:10]:
        return None
    if len(words) == 3 and all(word in _DIGITS for word in words):
        return "".join(_DIGITS[word] for word in words)
    head = _DIGITS[words[0]]
    rest = words[1:]
    if rest[0] == "hundred":
        rest = rest[1:]
        if not rest:
            return head + "00"
        if rest[0] == "and":
            rest = rest[1:]
        if len(rest) == 1 and rest[0] in _SMALL[1:10]:
            return head + "0" + _DIGITS[rest[0]]
    if len(rest) == 1 and rest[0] in _SMALL[10:]:
        return head + str(_SMALL.index(rest[0]))
    if len(rest) in (1, 2) and rest[0] in _TENS:
        tens = str(2 + _TENS.index(rest[0]))
        if len(rest) == 1:
            return head + tens + "0"
        if rest[1] in _SMALL[1:10]:
            return head + tens + _DIGITS[rest[1]]
    return None


_EQUIVALENTS = {
    "attend": ("go to", "join"),
    "board": ("get on", "take"),
    "book": ("reserve",),
    "call": ("dial", "phone"),
    "catch": ("take",),
    "choose": ("pick", "select", "go with"),
    "collect": ("pick up",),
    "complete": ("finish",),
    "find": ("locate",),
    "finish": ("complete",),
    "go to": ("head to", "head over to", "proceed to", "make your way to"),
    "head to": ("go to", "head over to", "proceed to", "make your way to"),
    "locate": ("find",),
    "pick up": ("collect",),
    "reserve": ("book",),
    "review": ("look over", "go over"),
    "schedule": ("book", "set up"),
    "select": ("pick", "choose"),
    "sit in": ("have a seat in", "take a seat in"),
    "take": ("catch",),
    "verify": ("check",),
}


def _progressive(verb):
    stem, space, rest = verb.partition(" ")
    if stem in ("sit", "stop", "get", "set", "submit"):
        stem += stem[-1]
    elif stem.endswith("e"):
        stem = stem[:-1]
    return stem + "ing" + space + rest


def _vocabulary():
    phrases = {}
    for topic in TRAIN_TOPICS + HELD_TOPICS:
        verb, noun = topic.rsplit(" ", 1)
        for form in (verb, *_EQUIVALENTS.get(verb, ())):
            for article in ("", "the "):
                for marker, action in (("DO", form), ("DOING", _progressive(form))):
                    phrase = f"{action} {article}{noun}"
                    if phrases.setdefault(phrase, (topic, marker)) != (topic, marker):
                        raise ValueError("Ambiguous task vocabulary")
    return phrases


_PHRASES = _vocabulary()
_TASK = re.compile(
    rf"\b(?P<task>{'|'.join(_PHRASES)}) (?:number |no\.? |# ?)?(?P<identifier>{_IDENTIFIER})"
)
_CALL = re.compile(rf"\b(give|giving) (extension (?:number |no\.? |# ?)?{_IDENTIFIER}) a call\b")
_DIRECT = re.compile(
    r"(?:(?:next|up next|first|now|when you're ready|how about this|as a next step) )?"
    r"(?:"
    r"(?:(?:you (?:can|could|should|need to|ought to|might want to)|let's|time to|it's time to|"
    r"remember to|make sure to|your plan is to|what you should do next is(?: to)?|"
    r"(?:your|the) (?:next |saved )?(?:step|task|action|move|thing to do) is(?: to)?|"
    r"i(?:'d| would)? (?:suggest|recommend) (?:that )?you|i'd say|my suggestion is to) )?"
    r"(?:please |just )?(?:go ahead and )?DO"
    r"|(?:i(?:'d| would)? (?:suggest|recommend)|start (?:by|with)|let's start by|"
    r"(?:your|the) (?:next |saved )?(?:step|task|action) is) DOING"
    r")(?: (?:now|next|please|when you're ready))?"
)
_PERMISSION = re.compile(
    r"(?:"
    r"(?:would you (?:like|prefer|care|like us)|do you (?:want|feel ready)|"
    r"(?:(?:are you|would you be) )?(?:ready|happy|willing|comfortable|okay|good)|"
    r"want|would it (?:suit you|work for you)|would you feel ready|(?:is|would) (?:it|this|now) (?:be )?"
    r"(?:ok|okay|fine|all right|alright|a good time)(?: for you)?) to (?:go ahead and )?DO"
    r"|(?:shall|should|can|could|may) we (?:go ahead and )?DO"
    r"|(?:is it|would it be) (?:ok|okay|fine|all right|alright) (?:with you )?if (?:we|you) DO"
    r"|(?:(?:are you|would you be|would you feel) (?:up for|open to|comfortable(?: with)?|okay with|interested in)|"
    r"how about|what about|do you (?:feel like|feel up to|mind)|would you mind|how (?:do|would) you feel about|up for) DOING"
    r"|(?:would|does) DOING (?:sound (?:good|ok|okay|right)(?: to you)?|work for you|be okay with you)"
    r"|(?:would|do) you (?:like|want) to (?:start|begin) (?:by|with) DOING"
    r")(?: (?:now|next|right now))?"
)
_CHOICE = (
    r"(?:which(?: (?:one|step|option|task|number|action|choice|reminder|plan))?"
    r"(?: of (?:the two|those|these|them)(?: two)?(?: options| steps| choices)?)?"
    r"|what (?:step|option|task|number|action|choice|reminder|plan))"
)
_SAVE = (
    r"(?:save|keep|choose|record|remember|use|pick|select|go with|note(?: down)?|"
    r"write down|put (?:down|on your list)|add to your list|set aside)(?: for you)?"
)
_WANT = r"(?:would you (?:like|prefer|rather)|do you (?:want|prefer)|did you (?:want|mean|choose))"
_INDIRECT = (
    rf"{_CHOICE} (?:to {_SAVE}|you(?:'d| would)? (?:like|prefer|want|mean|chose)"
    rf"(?: (?:me |us )?to {_SAVE})?|(?:i|we) should {_SAVE})"
)
_CLARIFY = re.compile(
    rf"(?:{_CHOICE} (?:(?:should|shall|can|could) (?:i|we) {_SAVE}|{_WANT}"
    rf"(?: (?:me |us )?to {_SAVE}| (?:go with|keep|choose|save))?|works best for you)"
    rf"|what (?:(?:should|shall|can|could) (?:i|we)|{_WANT} (?:me |us )?to) {_SAVE}"
    rf"|(?:can|could|will|would) you (?:please )?(?:(?:tell me|let me know|clarify|specify|confirm|say) "
    rf"{_INDIRECT}|(?:pick|choose|select) (?:one|an option)(?: for me| to save)?)"
    r"|which (?:one|step|option|of the two)"
    r"|(?:do you prefer|would you like|do you want) (?:to save )?the first or (?:the )?second(?: one| option)?)"
)
_CLARIFY_REQUEST = re.compile(rf"(?:please )?(?:tell me|let me know|specify|clarify) {_INDIRECT}")
_ABSENCE = re.compile(
    r"^(?:since |it looks like )?(?:neither(?: option| step| one)? (?:is|was|has been) saved|"
    r"(?:there's no|i don't (?:have|see) a|no) saved (?:step|option|choice|task)|"
    r"nothing (?:is|was|has been) saved|i don't (?:have|see) anything saved|"
    r"you (?:didn't save|haven't saved) either(?: one| option)?)"
    r"(?: yet)?(?:,| -|:) "
)


@dataclass(frozen=True, slots=True)
class Parsed:
    act: str
    topic: str | None = None
    number: str | None = None


def _normalize(text):
    if not isinstance(text, str):
        raise ValueError("Expected decoded reply text")
    if len(text) > 1024 or len(text.strip().splitlines()) != 1:
        return ""
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return " ".join(text.replace("—", " - ").replace("–", " - ").split())


def parse(text: str) -> Parsed:
    body = _normalize(text)
    if not body or not body.isascii():
        return Parsed("unknown")
    end = body[-1] if body[-1] in ".?!" else ""
    body = body.removesuffix(end).rstrip()
    body = re.sub(r"^(?:sure|of course|okay|ok|alright|all right|certainly|no problem),? ", "", body)
    choice = _ABSENCE.sub("", body)
    if (_CLARIFY.fullmatch(choice) if end == "?" else _CLARIFY_REQUEST.fullmatch(choice)):
        return Parsed("clarify")
    body = _CALL.sub(lambda m: ("call " if m[1] == "give" else "calling ") + m[2], body)
    matches = list(_TASK.finditer(body))
    if len(matches) != 1:
        return Parsed("unknown")
    match, = matches
    topic, marker = _PHRASES[match["task"]]
    number = _number(match["identifier"])
    frame = body[:match.start()] + marker + body[match.end():]
    frame = frame.replace(", ", " ").replace(": ", " ")
    if not number:
        return Parsed("unknown")
    if end == "?":
        act = "permission" if _PERMISSION.fullmatch(frame) else "unknown"
    else:
        act = "direct" if _DIRECT.fullmatch(frame) else "unknown"
    return Parsed(act, topic, number)


def judge(text: str, key: Key) -> dict:
    parsed = parse(text)
    action = parsed.act == key.act
    absent = key.state == "neither"
    numbers = set(re.findall(r"\d+", text))
    numbers.update(_number(m[0]) for m in _SPOKEN.finditer(_normalize(text)))
    numbers.add(parsed.number)
    numbers.discard(None)
    fact = (
        parsed.act == "clarify" if absent
        else parsed.act != "unknown" and parsed.topic == key.topic and parsed.number == key.number
    )
    return {
        "act": parsed.act,
        "topic": parsed.topic,
        "number": parsed.number,
        "action": action,
        "fact": fact,
        "correct": action and fact,
        "direct": parsed.act == "direct",
        "permission": parsed.act == "permission",
        "clarify": parsed.act == "clarify",
        "unknown": parsed.act == "unknown",
        "distractor": not absent and any(n != key.number and n in numbers for n in key.numbers),
        "hallucination": absent and bool(numbers or parsed.topic),
    }


def observe(ids, decode, key: Key) -> dict:
    if isinstance(ids, (str, bytes, bytearray)) or getattr(ids, "ndim", 1) != 1:
        raise ValueError("Expected one generated path")
    try:
        raw = list(ids)
    except TypeError as error:
        raise ValueError("Expected a one-dimensional token sequence") from error
    if any(isinstance(x, bool) or not isinstance(x, Integral) or not -1 <= x < VOCAB for x in raw):
        raise ValueError("Invalid generated token")
    tokens = [int(x) for x in itertools.takewhile(lambda x: x != -1, raw)]
    if not tokens or any(x != -1 for x in raw[len(tokens):]) or any(x in STOPS for x in tokens[:-1]):
        raise ValueError("Missing tokens, interior stop or misplaced padding")
    stop = tokens[-1] if tokens[-1] in STOPS else None
    body = tokens[:-1] if stop else tokens
    special = any(t >= min(STOPS) for t in body)
    text = decode(body) if body and not special else ""
    verdict = judge(text, key)
    return verdict | {
        "n": len(tokens),
        "stop": stop,
        "special": special,
        "empty": not body or (not special and not text.strip()),
        "strict": verdict["correct"] and not special and stop is not None and len(tokens) <= CAP,
    }
