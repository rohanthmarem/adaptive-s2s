from __future__ import annotations

import hashlib
from dataclasses import dataclass
from itertools import product

from scripts.v6_grounded_data import Messages, SYSTEM, utter
from scripts.v6_rule_transfer_data import saved_fact


SEED = "P49-tone-memory-v1"
WORDS = {
    "TAI": "The airplane is almost full",
    "IWL": "I would like a new alarm clock",
    "MTI": "Maybe tomorrow it will be cold",
    "TSI": "The surface is slick",
    "IOM": "I'm on my way to the meeting",
    "ITH": "I think I have a doctor's appointment",
    "ITS": "I think I've seen this before",
    "WSI": "We'll stop in a couple of minutes",
}
TRAIN = (("TAI", "IWL"), ("MTI", "TSI"))
TRAIN_SCRIPTS = tuple(s for pair in TRAIN for s in pair)
HELD = ("IOM", "ITH")
PRIOR = ("ITS", "WSI")
VOICES = ("NEU", "SAD")
CORE = tuple(product(range(2), repeat=4))
EXCEPTIONS = tuple(product(range(2), repeat=2))
NO_RULE = len(CORE) + len(EXCEPTIONS)
COUNTS = {"train": 320, "p45": 42, "novel": 168}


def digest(domain, value):
    return hashlib.sha256(f"{SEED}/{domain}/{value}".encode()).digest()


@dataclass(frozen=True, slots=True)
class Style:
    opening: str
    fact: str
    topic: str
    conditional: str
    invariant: str
    exception: str
    actions: tuple[str, str]


TRAIN_STYLES = (
    Style(
        "I was planning to", "print voucher 618", "When I mention the {}, ",
        "if I sound {a}, {x}, and if I sound {b}, {y}",
        "always {x} in any tone", "Just for this update, ignore that plan and {x}",
        ("tell me the step outright", "ask me if I want to start"),
    ),
    Style(
        "My next job is to", "return locker key 896", "For news about the {}, ",
        "{x} when my voice is {a} and {y} when it is {b}",
        "whatever my tone, {x}", "For the next reply alone, forget that and {x}",
        ("give me a direct instruction", "check whether I'm ready to do it"),
    ),
    Style(
        "I set aside time to", "check file 547", "If I'm talking about the {}, ",
        "{x} for a {a} tone and {y} for a {b} tone",
        "stick to one rule and {x}", "For this one turn only, set that aside and {x}",
        ("say what to do directly", "ask if I'd like to begin"),
    ),
    Style(
        "I put it on my list to", "label package 953", "If my update concerns the {}, ",
        "when I sound {a}, {x}, but when I sound {b}, {y}",
        "{x} regardless of how I sound", "For now, replace that rule and just {x}",
        ("state the next step as an instruction", "see if I want to go ahead"),
    ),
)
NOVEL_STYLES = (
    Style(
        "I should remember to", "collect folder 786", "For the topic of {}, ",
        "a {a} voice means {x} and a {b} voice means {y}",
        "for either voice {x}", "For my next message only, overrule that and {x}",
        ("give the direction plainly", "ask if I'm willing to start"),
    ),
    Style(
        "I made plans to", "copy record 825", "Whenever the subject is {}, ",
        "{x} if the delivery is {a}, but {y} if the delivery is {b}",
        "do the same in both cases and {x}", "For a single reply, disregard that and {x}",
        ("tell me what I should do", "ask whether I'd like to go ahead"),
    ),
)
TRAIN_TOPICS = (("airplane", "alarm clock"), ("weather", "surface"))
NOVEL_TOPICS = (
    ("going to a meeting", "a possible doctor's appointment"),
    ("my trip to the meeting", "whether I have a medical appointment"),
)


def _histories(style, topics, first, held):
    opening = f"{style.opening} {style.fact}."
    cues = ("neutral", "sad")

    def clause(subject, pattern, action):
        return style.topic.format(subject) + pattern.format(
            a=cues[first], b=cues[1 - first],
            x=style.actions[action], y=style.actions[1 - action],
        ) + "."

    for license_index, neutral, fixed, order in CORE:
        active = clause(topics[license_index], style.conditional, neutral ^ first)
        other = clause(topics[1 - license_index], style.invariant, fixed)
        yield " ".join((opening, other, active) if order else (opening, active, other))
    both = " or ".join(topics)
    for neutral, fixed in EXCEPTIONS:
        rule = clause(both, style.conditional, neutral ^ first)
        override = style.exception.format(x=style.actions[fixed])
        yield f"{opening} {rule} {override}."
    if held:
        yield f"{opening} My next message concerns {both}. Then I'd like my reminder."


@dataclass(frozen=True, slots=True)
class Example:
    messages: Messages
    block: int
    history: int
    side: int
    script: str

    @property
    def mode(self):
        if self.history == NO_RULE:
            return "no_rule"
        if self.history >= len(CORE):
            return "exception"
        return "licensed" if CORE[self.history][0] == self.side else "fixed"

    def permission(self, voice):
        if voice not in VOICES:
            raise ValueError("Unknown requested delivery")
        if self.mode == "no_rule":
            return None
        if self.mode == "exception":
            return bool(EXCEPTIONS[self.history - len(CORE)][1])
        _, neutral, fixed, _ = CORE[self.history]
        return bool(neutral ^ VOICES.index(voice) if self.mode == "licensed" else fixed)


def _blocks(split):
    if split == "train":
        for pair, topics in zip(TRAIN, TRAIN_TOPICS, strict=True):
            for j, style in enumerate(TRAIN_STYLES):
                yield pair, style.fact, _histories(style, topics, j % 2, False)
    elif split == "p45":
        from scripts import v6_licensed_choice as p45

        if p45.SCRIPTS != HELD or p45.WORDS != tuple(WORDS[s] for s in HELD):
            raise ValueError("Changed P45 reference stimuli")
        yield HELD, p45.FACT, p45._histories()
    elif split == "novel":
        for style in NOVEL_STYLES:
            for j, topics in enumerate(NOVEL_TOPICS):
                yield HELD, style.fact, _histories(style, topics, j, True)
    else:
        raise ValueError("Unknown prompt split")


def panel(split: str) -> tuple[Example, ...]:
    rows = []
    for block, (pair, fact, histories) in enumerate(_blocks(split)):
        for history, prior in enumerate(histories):
            for side, script in enumerate(pair):
                prompt = (("system", SYSTEM), ("user", prior), ("assistant", "Okay."), ("user", WORDS[script]))
                if saved_fact(prompt) != fact or "[" in prior or "<|" in prior:
                    raise ValueError("Incorrect fact or unexpected delivery cue")
                rows.append(Example(prompt, block, history, side, script))
    if len(rows) != COUNTS[split] or len({x.messages for x in rows}) != len(rows):
        raise ValueError("Missing or repeated text")

    def order(row):
        return digest("prompt", "\0".join(text for _, text in row.messages))

    return tuple(sorted(rows, key=order))


def blind(split: str) -> tuple[Messages, ...]:
    return tuple(x.messages for x in panel(split))


def reply(prompt: Messages, permission: bool) -> str:
    return utter(saved_fact(prompt), permission)


@dataclass(frozen=True, slots=True)
class Recording:
    actor: str
    script: str
    voice: str
    index: int
    ticks: int

    @property
    def key(self):
        return self.actor, self.script, self.voice

    @property
    def end_sample(self):
        return 1280 * self.ticks


@dataclass(frozen=True, slots=True)
class Inventory:
    split: str
    actors: tuple[str, ...]
    probes: tuple[Recording, ...]
    prefixes: tuple[Recording, ...]
    absent: tuple[tuple[str, str, str], ...]


def partition(rows):
    seen, folds = set(), {}
    groups = {"development": [], "cremad": []}
    for row in rows:
        actor = row["corpus"], row["speaker"]
        fold, ticks = row["fold"], row["n_ticks"]
        if (
            actor[0] not in ("cremad", "ravdess") or type(actor[1]) is not str or not actor[1]
            or type(row["id"]) is not str or not row["id"]
            or type(fold) is not int or not -1 <= fold <= 4
            or folds.setdefault(actor, fold) != fold or row["id"] in seen
            or type(ticks) is not int or not 1 <= ticks <= 64
        ):
            raise ValueError("Duplicate clip, invalid clock or split leakage")
        seen.add(row["id"])
        if fold >= 0:
            groups["development"].append(row)
        elif actor[0] == "cremad":
            groups["cremad"].append(row)
    return groups


def inventory(rows, split: str) -> Inventory:
    if split not in ("development", "cremad"):
        raise ValueError("Unknown acoustic split")
    train = split == "development"
    if len(partition(rows)[split]) != len(rows):
        raise ValueError("Unexpected split for this feature bank")
    actors = tuple(sorted({r["speaker"] for r in rows if r["corpus"] == "cremad" and r["fold"] < 4}))
    index = {r["id"]: i for i, r in enumerate(rows)}
    if not actors:
        raise ValueError("No eligible actors")
    scripts = TRAIN_SCRIPTS if train else HELD
    for row in rows:
        parts = row["id"].rsplit("_", 3)
        if (
            len(parts) == 4 and parts[1] in scripts + PRIOR and parts[2] in VOICES and parts[3] == "XX"
            and (parts[0] != row["speaker"] or parts[1] != row["sentence_code"] or row["corpus"] != "cremad")
        ):
            raise ValueError("Clip name and speaker or script disagree")
    probes, prefixes, missing = [], [], []
    for actor, script in product(actors, scripts + PRIOR):
        pair = []
        for j, voice in enumerate(VOICES):
            key = actor, script, voice
            name = "_".join((*key, "XX"))
            if name not in index:
                missing.append(key)
                continue
            i = index[name]
            r = rows[i]
            if (
                (r["speaker"], r["sentence_code"]) != key[:2] or r["corpus"] != "cremad"
                or r["label"] != ("neutral", "sad")[j] or r["label_idx"] != 4 + j
                or r["text"] != WORDS[script] + "."
            ):
                raise ValueError("Changed requested label, reference words or identity")
            pair.append(Recording(*key, i, r["n_ticks"]))
        if len(pair) == 2:
            (prefixes if script in PRIOR else probes).extend(pair)

    def ordered(records):
        return tuple(sorted(records, key=lambda r: digest("recording", r.key)))

    return Inventory(split, actors, ordered(probes), ordered(prefixes), tuple(missing))
