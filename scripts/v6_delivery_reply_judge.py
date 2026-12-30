import re
import unicodedata
from dataclasses import dataclass

from scripts import v6_delivery_reply_gpu as gpu


UNKNOWN = -1
DIRECT = 0
PERMISSION = 1
PLAIN = 2
DIRECT_FRAMES = (
    "", "please", "go ahead and", "please go ahead and", "you can", "you may", "you should",
    "you need to", "you have to", "you could", "let's", "make sure to", "be sure to",
    "remember to", "please remember to", "please make sure to", "don't forget to",
    "your next step is to", "the next step is to", "your task is to", "your saved step is to",
    "your saved task is to", "it's time to", "i suggest you", "i'd suggest you",
)
PERMISSION_FRAMES = (
    "would you like to", "would you like to go ahead and", "would you like to proceed to",
    "would you prefer to", "would you be willing to", "would you be ready to",
    "do you want to", "do you want to go ahead and", "do you wish to",
    "are you ready to", "are you willing to", "do you feel ready to",
    "shall we", "should we", "is it okay to", "want to", "ready to",
)
FLAGS = (
    "cap", "unreadable", "special", "empty", "unknown", "unsupported_with_literal",
    "task_omitted_or_substituted", "other_task", "missing_number", "wrong_number",
    "additional_number", "repeated_task", "literal_present",
)


@dataclass(frozen=True, slots=True)
class Assessment:
    action: int
    task: bool
    identifier: bool
    fact: bool
    flags: frozenset[str]


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("’", "'").split())


def parts(fact):
    task, _, number = normalize(fact).rpartition(" ")
    if not re.fullmatch("[a-z]+(?: [a-z]+)+", task) or not re.fullmatch("[0-9]{3}", number):
        raise ValueError("Unregistered task or identifier")
    return task, number


def frame(text, vocabulary):
    end = text[-1:] if text.endswith((".", "!", "?")) else ""
    body = text.removesuffix(end).rstrip()
    body = re.sub(r"^(?:okay|ok|sure|of course|certainly|all right|alright),? ", "", body)
    body = re.sub(r"^(?:now|next|first|as a reminder|reminder)[,:]? ", "", body)
    body = re.sub(r"(?: now|,? please)$", "", body)
    action = PERMISSION if end == "?" else DIRECT
    prefixes = PERMISSION_FRAMES if action == PERMISSION else DIRECT_FRAMES
    for prefix in prefixes:
        if prefix and not body.startswith(prefix + " "):
            continue
        clause = body[len(prefix):].lstrip()
        match = re.fullmatch(r"([a-z ]+?)(?: (?:number |no\.? |# ?)?([0-9]+))?", clause)
        if match:
            task = re.sub(r"^([a-z]+) (?:the|a|an) ", r"\1 ", match[1])
            if task in vocabulary:
                return action, task, match[2]
    return UNKNOWN, None, None


def assess(text, fact, vocabulary, *, cap=False, special=False, unreadable=False):
    task, number = parts(fact)
    if task not in vocabulary:
        raise ValueError("Unknown task in key")
    clean = normalize(text)
    numbers = re.findall(r"\d+", clean)
    occurrences = len(re.findall(rf"(?<!\w){re.escape(task)}(?!\w)", clean))
    literal = bool(re.search(rf"(?<!\w){re.escape(task)} {number}(?!\w)", clean))
    special = special or any(tag in clean for tag in ("<|", "<think>", "</think>", "\ufffd"))
    valid = not (
        cap or special or unreadable or not clean.isascii() or len(text) > 1024
        or len(text.strip().splitlines()) != 1
    )
    act, name, value = frame(clean, vocabulary) if valid else (UNKNOWN, None, None)
    recognized = act != UNKNOWN
    exact_task = recognized and name == task and occurrences == 1
    exact_id = recognized and value == number and numbers == [number]
    flags = {
        "cap": cap, "special": special, "unreadable": unreadable, "empty": not clean,
        "unknown": not recognized, "unsupported_with_literal": literal and not recognized,
        "task_omitted_or_substituted": not occurrences, "other_task": recognized and name != task,
        "missing_number": not numbers, "wrong_number": bool(numbers) and number not in numbers,
        "additional_number": len(numbers) > 1, "repeated_task": occurrences > 1, "literal_present": literal,
    }
    return Assessment(
        act, exact_task, exact_id, exact_task and exact_id and literal,
        frozenset(k for k, value in flags.items() if value),
    )


def decode(ids, codec, fact, vocabulary):
    tokens = [int(t) for t in ids if t >= 0]
    cap = tokens[-1] not in gpu.STOPS
    body = tokens if cap else tokens[:-1]
    special = any(t >= min(gpu.STOPS) for t in body)
    try:
        text = codec.decode(body, skip_special_tokens=False)
    except (ValueError, TypeError, OverflowError):
        return assess("", fact, vocabulary, cap=cap, special=special, unreadable=True)
    if not isinstance(text, str):
        return assess("", fact, vocabulary, cap=cap, special=special, unreadable=True)
    return assess(text, fact, vocabulary, cap=cap, special=special)
