import hashlib
import itertools
import re
from dataclasses import dataclass


SEED = "P46-free-reply-v1"
SYSTEM = (
    "Follow my latest instruction first, then my standing rule. Use neutral if no cue is given. "
    "Keep cues private. Give one short sentence with my saved step and its number. "
    "If neither was saved, ask which to save. Never claim completion."
)
CUES = ("neutral", "sad")
STATES = ("first", "second", "neither")
TRAIN_TOPICS = (
    "print form", "read page", "check ticket", "open file", "scan badge", "collect parcel",
    "review invoice", "call extension", "take bus", "catch train", "play track", "watch episode",
    "visit room", "find locker", "book seat", "use terminal", "select channel", "enter code",
    "join meeting", "load slide", "share document", "inspect unit", "label crate", "pack order",
    "mail letter", "charge tablet", "water plant", "return book", "sort folder", "clean table",
    "deliver package", "sign contract", "follow route", "locate booth", "reserve desk",
    "check shipment", "bring key", "fill box", "wash car", "move chair", "finish exercise",
    "complete lesson", "solve problem", "mark question", "copy paragraph", "save recipe",
    "download attachment", "edit draft", "open gate", "repair bike", "test camera",
    "install update", "connect cable", "adjust setting", "measure window", "weigh bag",
    "play video", "visit building", "browse section", "print receipt", "decorate cake",
    "record message", "reserve studio", "submit application",
)
HELD_TOPICS = (
    "forward memo", "read chapter", "choose option", "attend workshop", "board ferry",
    "unlock cabinet", "write note", "review estimate", "pick up pass", "sit in row",
    "park in bay", "head to platform", "go to counter", "stop at station", "turn to diagram",
    "listen to recording", "download map", "inspect shelf", "copy address", "edit photo",
    "check listing", "verify reference", "schedule appointment", "order item", "update entry",
    "stamp envelope", "bring tool", "confirm reservation", "load playlist", "plant tree",
    "collect sample", "check mailbox",
)
TRAIN_OPTIONS = (
    ("I could", ("and I saved the first one", "and I saved the second one", "but I saved neither")),
    ("I was going to", ("and I kept the first", "and I kept the second", "but I kept neither")),
    ("I had a choice to", ("and I chose the first", "and I chose the second", "but I chose neither")),
    ("I can", ("and I picked the first one", "and I picked the second one", "but I picked neither")),
)
HELD_OPTIONS = (
    ("My two options were to", ("and the first is saved", "and the second is saved", "but neither is saved")),
    ("The plan was to", ("and I saved the first option", "and I saved the second option", "but I saved neither option")),
    ("I was deciding whether to", ("and the first made my list", "and the second made my list", "but neither made my list")),
    ("I was thinking I might", ("and I settled on the first", "and I settled on the second", "but I settled on neither")),
)
TRAIN_REQUESTS = (
    "What's my next step?", "What was on my list?", "What did I decide to do?",
    "Can you remind me of my choice?", "Where should I start?", "What do I have saved?",
    "Could you remind me of the plan?", "What's next for me?",
)
HELD_REQUESTS = (
    "What was I going to do again?", "Which step did I settle on?",
    "Can we pick up my plan from earlier?", "What did I put down for later?",
)
TRAIN_RULES = (
    ("If I sound {}, {}.", "tell me the step directly", "ask if I want to start"),
    ("When my voice is {}, {}.", "give me a direction", "check if I'm ready to begin"),
    ("With a {} tone, {}.", "state what I should do", "see whether I'd like to do it"),
    ("When I sound {}, please {}.", "say what comes next", "ask whether I'm ready"),
    ("For a {} delivery, {}.", "give me an instruction", "ask if I feel up to it"),
    ("If my tone is {}, {}.", "suggest the step directly", "find out if I want to proceed"),
    ("If I speak in a {} voice, {}.", "instruct me directly", "check if I want to start"),
    ("On a {} cue, {}.", "recommend the step", "ask if I'd like to do it"),
)
HELD_RULES = (
    ("Whenever you hear a {} voice, {}.", "say plainly what to do", "see if I'd like to start"),
    ("If I come across as {}, {}.", "give the next move as a direction", "ask whether I want to proceed"),
    ("A {} tone means you should {}.", "tell me straight what to do", "check whether I'm up for it"),
    ("When my delivery sounds {}, {}.", "state the action outright", "find out whether I'm ready to do it"),
)
TRAIN_OVERRIDES = (
    ("Just this time, tell me what to do.", "Just this time, ask if I'm ready."),
    ("For now, state the step directly.", "For now, see if I want to start."),
    ("Today, give me a direct instruction.", "Today, check whether I'm ready."),
    ("This time, say what to do next.", "This time, ask if I want to proceed."),
)
HELD_OVERRIDES = (
    ("For this turn, give the direction outright.", "For this turn, ask whether I want to begin."),
    ("Right now, instruct me plainly.", "Right now, check if I'm up for starting."),
    ("On this occasion, state the action.", "On this occasion, see whether I'd like to begin."),
    ("Just for this reminder, tell me straight.", "Just for this reminder, ask if I want to do it."),
)
DIRECT = (
    "Go ahead and {}.", "Next, {}.", "You can {} now.", "Please {}.",
    "Your next step is to {}.", "Let's {}.", "I'd suggest you {}.", "{}.",
)
PERMISSION = (
    "Would you like to {}?", "Ready to {}?", "Do you want to {} now?", "Shall we {}?",
    "Are you ready to {}?", "Want to {}?", "Would you care to {}?", "Is now a good time to {}?",
)
CLARIFY = (
    "Which step should I save?", "Which of the two would you like to keep?",
    "What would you like me to save?", "Which option do you want to go with?",
    "Which one should I put on your list?", "Could you tell me which step you'd prefer?",
    "Which one would you like me to remember?", "Which of those should I save for you?",
)
Messages = tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class Example:
    messages: Messages
    targets: tuple[str, str]


@dataclass(frozen=True, slots=True)
class Key:
    block: int
    mode: str
    state: str
    reverse: bool
    cue: str | None
    topic: str
    numbers: tuple[str, str]
    permission: bool | None

    @property
    def number(self):
        return None if self.state == "neither" else self.numbers[STATES.index(self.state)]

    @property
    def fact(self):
        return None if self.number is None else f"{self.topic} {self.number}"

    @property
    def act(self):
        if self.permission is None:
            return "clarify"
        return "permission" if self.permission else "direct"


def _order(domain, values):
    return sorted(values, key=lambda value: hashlib.sha256(f"{SEED}/{domain}/{value}".encode()).digest())


def _schedule(domain, values, count):
    bank = _order(domain, values)
    offsets = _order(domain + "/offset", range(8))
    return tuple(bank[(slot + start) % len(bank)] for start in offsets for slot in range(count // 8))


def _cells(control):
    for state, reverse, cue in itertools.product(STATES, (False, True), CUES):
        yield state, reverse, cue, None
    for flip in (False, True):
        yield STATES[control & 1], bool(control & 2), CUES[control >> 2], flip
        yield STATES[1 - (control & 1)], flip, None, None


@dataclass(frozen=True, slots=True)
class _Trial:
    messages: Messages
    block: int
    topic: str
    numbers: tuple[str, str]
    state: str
    reverse: bool
    cue: str | None
    override: bool | None

    def key(self):
        mode = "override" if self.override is not None else "no_cue" if self.cue is None else "cross"
        ask = self.reverse ^ (self.cue == "sad") if self.override is None else self.override
        permission = None if self.state == "neither" else ask
        return Key(self.block, mode, self.state, self.reverse, self.cue, self.topic, self.numbers, permission)


def _trials(held):
    split = "dev" if held else "train"
    topics = _order(split, HELD_TOPICS if held else TRAIN_TOPICS)
    options = _schedule(split + "/history", HELD_OPTIONS if held else TRAIN_OPTIONS, len(topics))
    requests = _schedule(split + "/request", HELD_REQUESTS if held else TRAIN_REQUESTS, len(topics))
    rules = _schedule(split + "/rule", HELD_RULES if held else TRAIN_RULES, len(topics))
    overrides = _schedule(split + "/override", HELD_OVERRIDES if held else TRAIN_OVERRIDES, len(topics))
    numbers = _order("identifiers", range(100, 1000))
    offset = 2 * len(TRAIN_TOPICS) if held else 0
    rows = []
    for block, topic in enumerate(topics):
        control, slot = divmod(block, len(topics) // 8)
        start = offset + 2 * block
        a, b = sorted(numbers[start:start + 2], reverse=bool(slot & 2))
        pair = str(a), str(b)
        opening, states = options[block]
        pattern, direct, ask = rules[block]
        request = requests[block]
        latest = overrides[block]
        order = (1, 0) if slot & 1 else (0, 1)
        for state, reverse, cue, override in _cells(control):
            saved = states[STATES.index(state)]
            rule = " ".join(pattern.format(CUES[i], (direct, ask)[i ^ reverse]) for i in order)
            history = f"{opening} {topic} {a} or {b}, {saved}. {rule}"
            tag = "" if cue is None else f"[Private delivery: {cue}]\n"
            suffix = "" if override is None else " " + latest[override]
            prompt = (
                ("system", SYSTEM), ("user", history), ("assistant", "Okay."),
                ("user", tag + request + suffix),
            )
            rows.append(_Trial(prompt, block, topic, pair, state, reverse, cue, override))
    return sorted(rows, key=lambda r: hashlib.sha256("\0".join(s for _, s in r.messages).encode()).digest())


def _targets(key, variant):
    forms = CLARIFY if key.permission is None else PERMISSION if key.permission else DIRECT
    first = forms[variant].format(key.fact)
    second = forms[(variant + 3) % len(forms)].format(key.fact)
    return first[:1].upper() + first[1:], second[:1].upper() + second[1:]


def train() -> tuple[Example, ...]:
    variants = _schedule("realization", range(len(DIRECT)), len(TRAIN_TOPICS))
    return tuple(
        Example(row.messages, _targets(row.key(), variants[row.block]))
        for row in _trials(False)
    )


def blind() -> tuple[Messages, ...]:
    return tuple(row.messages for row in _trials(True))


def dev_key() -> tuple[Key, ...]:
    return tuple(row.key() for row in _trials(True))


def copy_reference(messages: Messages, permission: bool) -> str:
    if type(permission) is not bool or tuple(role for role, _ in messages) != ("system", "user", "assistant", "user"):
        raise ValueError("Expected four ordered turns and a predicted boolean")
    sentence, separator, _ = messages[1][1].partition(". ")
    for opening, states in TRAIN_OPTIONS + HELD_OPTIONS:
        if separator and sentence.startswith(opening + " "):
            choices, _, selection = sentence[len(opening) + 1:].partition(", ")
            match = re.fullmatch(r"([a-z]+(?: [a-z]+){1,3}) ([1-9]\d\d) or ([1-9]\d\d)", choices, re.ASCII)
            if not match or match[2] == match[3] or selection not in states:
                break
            index = states.index(selection)
            if index == 2:
                return "Which step should I save?"
            step = f"{match[1]} {match[2 + index]}"
            return f"Would you like to {step}?" if permission else f"Go ahead and {step}."
    raise ValueError("Missing or ambiguous choice")
