from __future__ import annotations

import re
from collections import Counter

from decode_release_boundary import Stream

from inkling_duplex.phrases import speakable

CASES = {
    "currency": [
        "It costs $1,234.56 today.¦Taxes are included.",
        "Please repay €19.95 by May 12.",
        "She saved 1,250,000 francs.",
        "Oh, that's $1,299.99 for both tickets.",
        "The balance was minus $3.50, plus tax.",
        "We owe them four hundred and fifty dollars.",
    ],
    "numeric": [
        "Arrive by 10:30 a.m. tomorrow.",
        "It's from 1.5 to 3.25 liters.",
        "We need version 2.4.0 for this.",
        "Dial 613-555-0118, then press #2.",
        "The train departs at 8:15 PM sharp.",
        "The address is 43.69 degrees north.",
        "Use 1/2 cup of oat milk.",
        "It starts on Sep. 18, 2027.",
    ],
    "names": [
        "Please call Dr. Ada Lovelace.¦She can help.",
        "Will Mr. J. R. Reed attend?",
        "The U.S. Consul lives on St. James St.",
        "Take the St. Louis train from New York City.",
        "That is Prof. N. K. Rao speaking.",
        "You can ask Ms. Ortiz, the new chair.",
        "Send it to Acme Inc. on Friday.",
        "Oh, that's Dr. Mary Jones.",
        "Her new manager is Jean-Paul Le Clerc.",
    ],
    "negation": [
        "Please do not, under any circumstances, open the door.",
        "Oh, that's not what I meant.",
        "Oh, that's never going to work.",
        "I would never tell you to do that.",
        "It isn't a yes, it's a no.",
        "I can’t make it today, but tomorrow is fine.",
        "There is absolutely no way to know yet.",
        "You must not sign until he calls.",
        "Oh no, we can't change it now.",
        "I'm sorry, I can't confirm that.",
    ],
    "list": [
        "We need bread, milk, and tea.",
        "The list includes apples, pears and bananas.",
        "The box contains nails, screws and tape.",
        "Bring these items: apples, pears, and limes.",
        "First, check the gate; second, read the sign.",
        "There are three steps: 1. Open settings.¦2. Press save.",
        "Take bus A, B, or C.",
        "Pick either the first or the second option.",
        "You can choose blue — or green — for the cover.",
    ],
    "prosody": [
        "A good place to start is the kitchen.",
        "Whatever you do, make sure it is safe.",
        "Oh, no.¦They're closing next week.",
        "Oh, okay.¦We can try later.",
        "Oh, I see.¦That makes sense.",
        "Wait, did you really say tomorrow?",
        "My plan was... well, I'm not sure.",
        "She asked “Are you coming? Right now?”¦I nodded.",
        "We can go (is that right? I forget) tomorrow.",
        "You won?!¦That's wonderful.",
        "Got it,¦I'll wait for your email.",
        "Sounds good,¦what time works?",
    ],
    "format": [
        "**Please keep** the _front door_ closed.",
        "Now open **Dr. Smith’s** file.",
        "# Setup\nUse the `save` command.",
        "It is **$2.95** per pound.",
        "“Oh, that's neat!” was her reply.",
        "One **small change** is all we need.",
        "You could ask ‘why’ instead.",
    ],
    "positive": [
        "Oh,¦that's fine.¦How are you feeling?",
        "Oh,¦that's a long walk.",
        "Oh,¦that sounds difficult.",
        "Wow,¦you’ve done it again!",
        "Ah,¦it’s already closed.",
        "Ha!¦That's funny.",
        "Oh,¦that's going to take a while.",
        "Ouch,¦that was a long meeting.",
    ],
}


def splits(text):
    pieces = re.findall(r"\s*(?:[A-Za-z]+|[0-9]+|[^a-zA-Z0-9\s])|\s+$", text)
    return (list(text), pieces, [text[i : i + 3] for i in range(0, len(text), 3)], [text])


def check(spec, mode):
    text = spec.replace("¦", " ")
    allowed = {speakable(text[:i]) for i, c in enumerate(spec) if c == "¦"}
    faults = set()
    for pieces in splits(text):
        if "".join(pieces) != text:
            raise ValueError("Chunker dropped input")
        stream = Stream(mode)
        emitted = []
        for i, piece in enumerate(pieces):
            emitted.extend(stream.feed(piece, i / 80))
        emitted.extend(stream.finish(len(pieces) / 80))
        phrases = [s.text for s in emitted if s.op == "confirm"]
        if stream.aborted or " ".join(phrases) != speakable(text):
            faults.add("words")
        for i in range(1, len(phrases)):
            if " ".join(phrases[:i]) not in allowed:
                faults.add("cut")
        if not all(any(c.isalnum() for c in p) for p in phrases):
            faults.add("empty")
    return faults


def audit(mode):
    by_group = Counter()
    failures = Counter()
    for kind, cases in CASES.items():
        for text in cases:
            faults = check(text, mode)
            by_group[kind] += int(bool(faults))
            failures.update(faults)
    return {
        "n": sum(map(len, CASES.values())),
        "failed": sum(by_group.values()),
        "categories": dict(by_group),
        "reasons": dict(failures),
        "chunkings": 4,
    }
