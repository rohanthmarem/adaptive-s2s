from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

BASE = "https://raw.githubusercontent.com/"
DATA = {
    "ewt": (BASE + "UniversalDependencies/UD_English-EWT/r2.17/en_ewt-ud-test.conllu",
            "b837531faddd54f5c89cf5259cfe5306b075556a9ff19b2271393df29c6b02f8"),
    "gum": (BASE + "UniversalDependencies/UD_English-GUM/r2.17/en_gum-ud-test.conllu",
            "b878a09cd66bac2a714cd15bc3d5eb81bfcb6f2f35c414168b161b029d31435b"),
    "golden": (BASE + "nipunsadvilkar/pySBD/5905f13be4fc95f407b98392e0ec303617a33d86/"
               "benchmarks/english_golden_rules.py",
               "dec5428d111a4ac0bc83eaa07ad13dd7eeb44519031b3d04a425b84c8db5a4c5"),
}


def source(folder, name, fetch=False):
    url, expected = DATA[name]
    path = folder / Path(url).name
    if fetch and not path.exists():
        from urllib.request import urlopen

        with urlopen(url, timeout=8) as handle:
            raw = handle.read(3_000_001)
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected source bytes for {name}")
    if fetch and not path.exists():
        folder.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as handle:
            handle.write(raw)
    return raw.decode()


@dataclass(frozen=True, slots=True)
class Passage:
    parts: tuple[str, ...]
    separators: tuple[str, ...]
    speakers: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.parts or len(self.separators) != len(self.parts) - 1:
            raise ValueError("Wrong number of sentence separators")
        if any(not p or p.strip() != p for p in self.parts):
            raise ValueError("A sentence must have non-whitespace edges")
        if self.speakers and len(self.speakers) != len(self.parts):
            raise ValueError("Speaker alignment failed")

    @classmethod
    def spaced(cls, parts):
        return cls(tuple(parts), (" ",) * (len(parts) - 1))

    @property
    def text(self):
        return "".join(p + s for p, s in zip(self.parts, (*self.separators, ""), strict=True))


def trailing_space(lines):
    skip = 0
    last = None
    for line in lines:
        if not line[:1].isdigit():
            continue
        fields = line.split("\t")
        identifier = fields[0]
        if "." in identifier:
            continue
        lower, _, upper = identifier.partition("-")
        if int(lower) <= skip:
            continue
        if upper:
            skip = int(upper)
        last = fields[-1].split("|")
    if last is None or any(k.startswith("SpacesAfter=") for k in last):
        raise ValueError("Unrecognized sentence ending")
    return "" if "SpaceAfter=No" in last else " "


def treebank(data):
    parts, spaces, speakers = [], [], []
    for block in data.strip().split("\n\n"):
        lines = block.splitlines()
        if parts and any(re.match(r"# new(?:par|doc)(?: |$)", line) for line in lines):
            yield Passage(tuple(parts), tuple(spaces[:-1]), tuple(speakers))
            parts, spaces, speakers = [], [], []
        text, = (line.removeprefix("# text = ") for line in lines if line.startswith("# text = "))
        speaker = next((line.removeprefix("# speaker = ") for line in lines if line.startswith("# speaker = ")), "")
        parts.append(text)
        speakers.append(speaker)
        spaces.append(trailing_space(lines))
    if parts:
        yield Passage(tuple(parts), tuple(spaces[:-1]), tuple(speakers))


def golden(data):
    assignment, = ast.parse(data).body
    if not isinstance(assignment, ast.Assign) or assignment.targets[0].id != "GOLDEN_EN_RULES":
        raise ValueError("Expected English Golden Rules only")
    for text, parts in ast.literal_eval(assignment.value):
        case = Passage.spaced(parts)
        if text != case.text:
            raise ValueError("Gold segmentation changed text")
        yield case


PAIRS = {
    "degree": ("She earned her Ph.D.", "Her advisor called.", "in linguistics."),
    "degree_ms": ("He finished an M.Sc.", "His next job starts Monday.", "in physics."),
    "title": ("The printed abbreviation is Dr.", "Please spell it out.", "on the form."),
    "initial": ("Her middle initial is K.", "Is that right?", "on my copy."),
    "initials": ("He goes by J. T.", "They remembered him.", "Morgan at work."),
    "measure": ("The sign says 20 m.", "Keep walking.", "from here."),
    "measure_ft": ("The clearance is 10 ft.", "Turn around.", "at low tide."),
    "measure_min": ("The trip takes 25 min.", "We still have time.", "by subway."),
    "clock": ("They close at 5 p.m.", "We can make it.", "on weekdays."),
    "country": ("I moved to the U.S.", "My sister stayed.", "last year."),
    "calendar": ("I chose Jan.", "Which month did you pick?", "25 as the deadline."),
    "quote": ("“Where did she go?”", "We looked outside.", "he asked."),
}

EXPLICIT = (
    ("Do you have a Ph.D.?", "How long did it take?"),
    ("Are you Dr. Lee?", "Can we talk?"),
    ("Was the title Dr.?", "Is it on the card?"),
    ("Is your middle initial J.?", "Mine is L."),
    ("Is that 25 kg?", "Where is the label?"),
    ("How tall is it in ft.?", "Please check again."),
    ("What did you pay?", "It cost $17.25.", "Did you want a receipt?"),
    ("The package weighs 3.5 kg.", "It weighs less than yours.", "Can I take it?"),
    ("The last day is June 5.", "6 people can join."),
    ("We measured 98.6 °F.", "That was yesterday.", "It dropped today."),
    ("The amount was $5.", "25 people paid.", "The rest went free."),
    ("She did it!", "She earned a Ph.D.!", "Are you proud?"),
    ("He said, “Can we go?", "I need to leave.”", "We went home."),
    ("“Please come in.”", "“Do I need a ticket?”", "“Only on weekends.”"),
    ("“Who is it?” he asked.", "I answered quietly."),
    ("Don't wait.", "We'll be late.", "Will you call me?"),
    ("Yes.", "Absolutely.", "Go ahead."),
    ("I can do that.", "What time?", "Is ten okay?", "Great."),
    ("She wrote (see p. 3).", "Can we check now?"),
    ("The note says 'come back tomorrow'.", "Should we?"),
    ("Wait a second...", "Now try again.", "Did that help?"),
)


def diagnostics():
    for key, (prefix, second, continuation) in PAIRS.items():
        yield key + "_stop", Passage.spaced((prefix, second))
        yield key + "_keep", Passage.spaced((prefix + " " + continuation,))
        yield key + "_alone", Passage.spaced((prefix,))
    for i, parts in enumerate(EXPLICIT):
        yield f"explicit_{i:02}", Passage.spaced(parts)


def corpus(name, folder):
    if name == "diagnostic":
        yield from diagnostics()
    else:
        reader = golden if name == "golden" else treebank
        for i, passage in enumerate(reader(source(folder, name))):
            yield f"{i:04}", passage
