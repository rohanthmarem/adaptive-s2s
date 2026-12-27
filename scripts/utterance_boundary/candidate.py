import re

from inkling_duplex.phrases import MARKUP, PhraseSplitter as Current, plain_typography, speakable

WORDS = re.compile(r"(?<!\S)(\S+)\s+")
END = re.compile(r"[.!?…,;:—–][\"')\]}»*_#`>|]*\s")
CLOSERS = "\"')]}»"
PAIRS = {"(": ")", "[": "]", "{": "}", "«": "»", '"': '"', "'": "'"}
PREFIX = re.compile(
    r"(?:[a-z]\.)+|(?:mr|mrs|ms|mx|dr|prof|rev|hon|sr|st|mt|lt|gen|sgt|capt|col|gov|sen|rep|maj|"
    r"vs|approx|fig|dept|incl|vol|ext|tel|pp|ref|pt|esp|ph|acct|addr|appt|asst|assn|bldg|mgr)\.|"
    r"(?:ph\.d|m\.sc)\.|(?:e\.g|i\.e)\.,"
)
SUFFIX = {"a.m.", "p.m.", "etc.", "jr.", "inc.", "ltd.", "co.", "ave.", "rd.", "min.", "sec."}
MONTHS = set("january february march april may june july august september october november december".split())
MONTHS |= {name[:3] for name in MONTHS} | {"sept"}
DAY = re.compile(r"(?:mon|tue|wed|thu|fri|sat|sun)\.,?|(?:mon|tues|wednes|thurs|fri|satur|sun)day,?")
NUMBER = re.compile(r"\d(?:st|nd|rd|th)?([.,:]?)$")
SCALES = {"thousand", "million", "billion", "trillion"}
UNITS = MONTHS | SCALES | set(("a.m p.m am pm percent dollar dollars cent cents pound pounds euro euros "
                              "usd cad eur gbp kg km cm mm ml hz °c °f").split())
REFERENCES = {"no.", "box", "room", "unit", "table", "section", "chapter", "page", "flight", "route"}
MONEY = re.compile(r"(?:[a-z]{0,3}[$€£¥₹]|usd|cad|eur|gbp)")
EXTENSION = 4
MAX_ENCLOSED = 16


def balance(word, stack):
    for i, char in enumerate(word):
        if char == "'" and i and word[i - 1].isalnum() and word[i + 1:i + 2].isalnum():
            continue
        if stack and stack[-1] == char:
            stack.pop()
        elif char in PAIRS and (char not in "\"'" or not i or not word[i - 1].isalnum()):
            stack.append(PAIRS[char])


def boundary(previous, word, following):
    left = word.strip("([{\"'«)]}»").casefold()
    following = MARKUP.sub("", following).lstrip()
    if left in SUFFIX:
        return following[0].isupper() if following else None
    if PREFIX.fullmatch(left) or MONEY.fullmatch(left):
        return False
    if (left.rstrip(".") in MONTHS or left in REFERENCES
            or left in {".", ",", ":", "/", "-", "–"} and NUMBER.search(previous)):
        return not following[0].isdigit() if following else None
    number = NUMBER.search(left)
    scale = left in SCALES and NUMBER.search(previous)
    if number or scale or DAY.fullmatch(left):
        if not following:
            return None
        if following[0].isdigit() or following[0] in ".:,/-–%":
            return False
        if number and number[1]:
            return True
        if number and following[0] == "(":
            return not following[1].isdigit() if len(following) > 1 else None
        choices = UNITS if number or scale else MONTHS
        token = following.split(maxsplit=1)[0].casefold()
        if len(token) == len(following) and any(w.startswith(token) for w in choices):
            return None
        return token.rstrip(".,;:!?" + CLOSERS) not in choices
    return True


def eligible(text, floor, clauses, cap, speculative=False, sentence_gap=None):
    count = opening = 0
    fallback = -1
    previous = ""
    stack = []
    plain = plain_typography(text)
    if not cap and not END.search(plain):
        return -1
    for match in WORDS.finditer(plain):
        word = MARKUP.sub("", match[1])
        if not word:
            continue
        count += 1
        if not stack:
            opening = count
        balance(word, stack)
        prior, previous = previous, word
        tail = word.rstrip(CLOSERS)
        sentence = tail.endswith((".", "!", "?", "…")) and count >= min(2, floor)
        if sentence_gap is not None:
            sentence = sentence_gap.match(text, match.end(1)) is not None
        clause = clauses and tail.endswith((",", ";", ":", "—", "–")) and count >= floor
        if not (sentence or clause or cap):
            continue
        if cap and count >= cap + EXTENSION and not speculative:
            return match.end()
        protected = stack and (speculative or count - opening < MAX_ENCLOSED)
        allowed = False if protected else boundary(prior, word, plain[match.end():])
        if allowed is None:
            return -1
        if not allowed:
            if cap and count >= cap and fallback > 0:
                return fallback
            continue
        if sentence or clause or cap and count >= cap:
            return match.end()
        if count >= min(floor, 2):
            fallback = match.end()
    return -1


def sentences(text, gap):
    text = text.strip()
    while (i := eligible(text, 1, False, 0, sentence_gap=gap)) > 0:
        yield text[:i].rstrip()
        text = text[i:]
    if text:
        yield text


class PhraseSplitter(Current):
    def _cut(self, text, speculative=False):
        first = self.emitted == 0
        floor = self.first_min_words if first else self.min_words
        cap = max(self.first_max_words, 0) if first else 0
        return eligible(text, floor, first, cap, speculative)

    def preview(self):
        if not self.buffer or self.buffer[-1] not in ".!?…,;:—–\"')]}»*_#`>|”’":
            return None
        phrase = speakable(self.buffer)
        if not phrase.rstrip(CLOSERS).endswith(tuple(".!?…,;:—–")):
            return None
        last = phrase.split()[-1].lower()
        if last.startswith(("www.", "http://", "https://")) or "@" in last:
            return None
        probe = self.buffer + " "
        if self._cut(probe, speculative=True) == len(probe):
            return phrase
        return None
