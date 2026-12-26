from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from inkling_duplex.phrases import speakable
from inkling_duplex.policy import final_cue

DAY = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
HOUR = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|[1-9]|1[0-2])"
CLOCK = rf"{HOUR}(?: (?:am|pm))?"
SLOT = rf"(?:{DAY}(?: at {CLOCK})?|{HOUR} (?:am|pm))"
ASSENT = re.compile(
    rf"(?:(?P<slot>{SLOT}) (?:works|is fine|works for me|is good)|"
    rf"yes (?:please |definitely )?(?:set|confirm|go with) (?P<direct>{SLOT}))"
)
UNCERTAIN = {"uncertain", "appeal", "filler", "cutoff", "hesitation", "partial_agree"}
MAX_HEAD_WORDS = 8


@dataclass(frozen=True)
class Guess:
    phrase: str
    at: float
    pieces: int


def heads(training):
    choices = defaultdict(lambda: defaultdict(set))
    for group, pieces, first in training:
        seen = ""
        for piece in pieces:
            seen += piece
            prefix = speakable(seen)
            if not prefix or not first.startswith(prefix) or prefix == first:
                break
            choices[prefix][first].add(group)
    selected = {}
    for prefix, candidates in choices.items():
        if len(candidates) != 1:
            continue
        phrase, groups = next(iter(candidates.items()))
        if len(phrase.split()) > MAX_HEAD_WORDS:
            continue
        if len(groups) >= 2 or (len(prefix.split()) >= 2 and phrase[len(prefix) :] in {".", "!", "?", ","}):
            selected[prefix] = phrase
    return selected


def anticipate(dictionary, events):
    seen = ""
    for i, (piece, at) in enumerate(events, 1):
        seen += piece
        prefix = speakable(seen)
        if prefix in dictionary:
            return Guess(dictionary[prefix], at, i)
        if len(prefix.split()) > MAX_HEAD_WORDS or re.search(r"[,.!?]\s", seen):
            break
    return None


def readback_slot(text, cue):
    tags = final_cue(text, cue)
    if not tags or "?" in text or any(tags.get(k) in {"high", "likely"} for k in UNCERTAIN):
        return None
    words = " ".join(text.casefold().replace(",", " ").strip(" .!").split())
    match = ASSENT.fullmatch(words)
    if not match:
        return None
    if match["slot"]:
        if tags.get("tone") != "neutral" or tags.get("terminal") not in {"fall", "flat"}:
            return None
        if tags.get("length") == "long" or tags.get("valence") == "neg":
            return None
    return match["slot"] or match["direct"]


def standalone_readback(slot, opener, body):
    if not slot or opener != "Got it," or not body.endswith("."):
        return False
    return body[:-1].strip().casefold() in {slot, f"{slot} works", f"{slot} it is"}


def has_verified_readback(text, cue, opener, confirmations, events, deadline):
    slot = readback_slot(text, cue)
    if not slot or opener != "Got it,":
        return False, None
    options = (f"{slot}.", f"{slot} works.", f"{slot} it is.")
    words = ""
    for piece, when in events:
        if when > deadline:
            break
        if len(confirmations) >= 2 and confirmations[1][0] <= when:
            break
        words += piece
        if words.startswith(opener):
            prefix = speakable(words[len(opener) :]).casefold()
            if not any(reply.startswith(prefix) for reply in options):
                return False, when
    if len(confirmations) >= 2 and confirmations[1][0] <= deadline:
        when, body = confirmations[1]
        return standalone_readback(slot, opener, body), when
    return False, deadline
