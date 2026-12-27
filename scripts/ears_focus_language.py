from __future__ import annotations

import re
from difflib import SequenceMatcher

import numpy as np

from scripts.ears_focus_audio import TEXT, check_weights, cpu_session
from scripts.spoken_reasoning_numbers import COUNTS, integer_words

FUNCTION = set("""
a an the to of for from at as in on by than with and but or if so then up into onto off through around out
are is were was have has had been be being do does did can could would should might must will shall
it its that's it's this that these those there here me i i'm i'd my your his her our their you we they he she
""".split())
TIME = set("""
am pm noon midnight o'clock oclock morning afternoon evening tonight night midday breakfast lunch
""".split())
DAYS = set("""
monday tuesday wednesday thursday friday saturday sunday today yesterday tomorrow week weekend month
january february march april may june july august september october november december
""".split())
AMOUNT = set(COUNTS) | {"hundred", "thousand", "million", "half", "quarter", "dozen", "couple"}
MONEY = set("dollar dollars pound pounds penny pence euro euros cent cents cash cost pay price".split())
PREP = {"from", "to", "at", "on", "in", "for", "by", "near", "around", "under", "behind", "inside", "outside"}
PHONES = {
    "two": "to", "too": "to", "four": "for", "won": "one", "ate": "eight", "their": "there",
    "they're": "there", "our": "hour", "new": "knew", "right": "write", "your": "you're",
}


def tokens(text):
    def expand(match):
        digits = match[0]
        if len(digits) > 5 or digits.startswith("0"):
            return " ".join(integer_words(int(d)) for d in digits)
        return integer_words(int(digits))

    spoken = re.sub(r"\d+", expand, text.casefold().replace("’", "'").replace(",", ""))
    return tuple(re.findall(r"[a-z]+(?:'[a-z]+)*", spoken))


def quoted(text):
    match = re.search(r'["“]([^"”]+)["”]', text)
    return tokens(match[1]) if match else ()


def stem(word):
    if len(word) > 4:
        word = re.sub(r"(?:'s|ies|ing|ed|s)$", "", word)
    return word.removesuffix("e") if len(word) > 4 else word


def similarity(a, b):
    if a == b:
        return 1.
    if PHONES.get(a, a) == PHONES.get(b, b):
        return .96
    if stem(a) == stem(b):
        return .94
    if min(len(a), len(b)) < 3:
        return 0.
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def locate(words, phrase):
    if not phrase:
        return None
    target = "".join(phrase).replace("'", "")
    best = None
    for i in range(len(words)):
        for width in range(1, min(len(phrase) + 1, len(words) - i) + 1):
            heard = "".join(words[i:i + width]).replace("'", "")
            if min(len(heard), len(target)) * 1.75 < max(len(heard), len(target)):
                continue
            quality = similarity(heard, target) - .045 * abs(width - len(phrase))
            if quality >= .64 and (not best or quality > best[2]):
                best = (i, i + width, quality)
    return best


def recover_span(first, second, span):
    if not span:
        return None
    match = SequenceMatcher(None, first, second, autojunk=False)
    if match.ratio() < .45:
        return None
    start, stop, _ = span
    for kind, a, b, c, d in match.get_opcodes():
        if kind == "replace" and a == start and b == stop and 0 < d - c <= stop - start + 1:
            return c, d, .6
        if kind == "equal" and a <= start < stop <= b:
            return c + start - a, c + stop - a, .9
    return None


def clip_slot(option):
    text = re.sub(r'["“][^"”]+["”]', "", option.lower())
    if re.search(r"\b(neither|same|equal|both|tie)\b", text):
        return 0
    if re.search(r"\b(first|before|1)\b", text):
        return 1
    if re.search(r"\b(second|after|2)\b", text):
        return 2
    if match := re.search(r"\b(one|two)\b", text):
        return 1 if match[1] == "one" else 2
    return None


def positive(query):
    question = query.question.casefold().replace("’", "'")
    if query.task == "query_or_confirm":
        first = re.search(r"\b(asking|question|query|checking|statement|stating|confirmation|confirming)\b", question)
        return first and first[1] in {"asking", "question", "query", "checking"}
    if query.task == "list_finished":
        return bool(re.search(r"\b(still to come|partway|pausing|continuing|(?<!no )more digits)\b", question))
    if query.task == "focus_fit_context":
        return not re.search(r"\b(doesn't|does not|different|wrong|unrelated|mismatch)\b", question)
    raise ValueError("Unexpected binary question")


def lexical_scores(words):
    return np.asarray([(.2 * min(len(word), 7) - .5) if word not in FUNCTION else -.65 for word in words])


def slot(label):
    terms = set(label)
    if "who" in terms or terms & {"person", "name", "whose", "whom"}:
        return "person"
    if "how" in terms and terms & {"many", "much", "long"} or terms & {"amount", "quantity", "number", "price", "cost"}:
        return "count"
    if terms & {"day", "date", "weekday", "month"}:
        return "day"
    if "time" in terms or "hour" in terms:
        return "time"
    if "when" in terms:
        return "when"
    if terms & {"origin", "departure"} or "where" in terms and "from" in terms:
        return "from"
    if "destination" in terms or "where" in terms and "to" in terms:
        return "to"
    if terms & {"where", "place", "location", "city", "address", "room", "area"}:
        return "place"
    if terms & {"type", "kind", "size", "colour", "color", "model", "brand", "which"}:
        return "attribute"
    if terms & {"happened", "action", "why"}:
        return "action"
    return "item"


def cues(words, index):
    word = words[index]
    context = words[max(0, index - 3):index]
    prep = next((w for w in reversed(context) if w in PREP), None)
    near = set(words[max(0, index - 1):index + 2])
    day = word in DAYS or any(similarity(word, d) >= .8 for d in DAYS if len(d) >= 5 and word.endswith("day"))
    count = word in AMOUNT
    clock = word in TIME or count and (bool(near & TIME) or prep == "at")
    return {
        "day": float(day),
        "time": 1. if clock else .52 if count else 0.,
        "when": 1. if day or clock else .36 if count else 0.,
        "count": .46 if clock and count else 1. if count or word in MONEY else 0.,
        "person": float(index == 0 or prep in {"for", "by", "to"}) * .72 if not day and not count else 0.,
        "from": float(prep == "from"),
        "to": float(prep == "to"),
        "place": .85 if prep and not (day or count or clock) else 0.,
        "attribute": .12 if day or count or clock else .44,
        "action": .75 if word.endswith(("ed", "ing")) else 0.,
        "item": 0. if day or count or clock else .24,
    }


def lexical_overlap(words, label):
    return np.array([max((similarity(w, v) for v in label), default=0.) for w in words])


def strengths(words, label):
    category = slot(label)
    anchor_words = set(label) - FUNCTION
    output = []
    for i in range(len(words)):
        value = cues(words, i)[category]
        if category == "attribute" and i + 1 < len(words) and words[i + 1] in anchor_words:
            value += .56
        output.append(value)
    return np.asarray(output)


def missing_slot(words, labels):
    overlap = np.asarray([lexical_overlap(words, label) for label in labels])
    given = np.clip((overlap - .57) / .35, 0., 1.)
    affinity = np.asarray([strengths(words, label) for label in labels])
    if len(labels) == 1:
        known = min(1., float(affinity.max()) * 1.3)
        return .54 - 1.25 * given[0] + 1.1 * (affinity[0] - .55 * known)
    contrast = given.mean(axis=0) - given
    return 1.75 * contrast + .78 * (affinity - affinity.mean(axis=0))


class SentenceEncoder:
    def __init__(self):
        from tokenizers import Tokenizer

        check_weights("text")
        self.engine = cpu_session(TEXT / "model.onnx")
        self.tokenizer = Tokenizer.from_file(str(TEXT / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

    def __call__(self, text):
        data = self.tokenizer.encode(text)
        if not 0 < len(data.ids) <= 128:
            raise ValueError("Unsupported text length")
        inputs = {"input_ids": data.ids, "token_type_ids": data.type_ids, "attention_mask": data.attention_mask}
        feed = {k.name: np.asarray([inputs[k.name]], np.int64) for k in self.engine.get_inputs()}
        h = self.engine.run(["last_hidden_state"], feed)[0]
        mean = h[0].mean(axis=0)
        norm = np.linalg.norm(mean)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid text embedding")
        return mean / norm


def correction_slot(words, labels, encoder):
    affinity = np.asarray([strengths(words, label) for label in labels])
    prior = affinity - affinity.mean(axis=0)
    if encoder is None:
        return prior
    vectors = np.stack([encoder(" ".join(label)) for label in labels])
    phrases = np.stack([encoder(" ".join(words[max(0, i - 1):i + 2])) for i in range(len(words))])
    isolated = np.stack([encoder(w) for w in words])
    similarity = vectors @ (.55 * isolated + .45 * phrases).T
    centered = similarity - similarity.mean(axis=0)
    return prior + 2.4 * (centered - centered.mean(axis=1, keepdims=True))
