import hashlib
import re
from dataclasses import dataclass


SYSTEM = (
    "You are my voice assistant. Follow my latest instruction first, then my standing rule. "
    "If there is no cue, use my neutral rule. "
    "Give one short sentence with the exact saved step and its number. "
    "Keep delivery cues private and never claim the step is done."
)
CUES = ("neutral", "sad")
TOPIC_PAIRS = (
    ("pick up order {} from the bakery", "collect parcel number {} from the depot"),
    ("take bus {} to the museum", "catch train {} to the airport"),
    ("send the receipt for booking {}", "print the directions for trail {}"),
    ("call extension {} about the keys", "check channel {} for weather updates"),
    ("return the projector to room {}", "bring the costumes to studio {}"),
    ("read page {} before class", "play track {} after dinner"),
    ("file the photo under case {}", "leave the bicycle at dock {}"),
    ("put the towels in locker {}", "park the van in space {}"),
    ("take the blue folder to desk {}", "move the display stand to booth {}"),
    ("review invoice {} with the accountant", "discuss proposal {} with the committee"),
    ("save recipe {} in my favorites", "add episode {} to my queue"),
    ("mail the form to box {}", "guide the boat to slip {}"),
)
TRAIN_TOPICS = tuple(seen for seen, _ in TOPIC_PAIRS) + (
    "attach the screenshot to ticket {}",
    "book a seat on flight {}",
    "photograph the serial plate on bike {}",
    "check whether unit {} needs a lamp",
    "charge the tablet in cart {}",
    "measure the window in cabin {}",
    "pack the sample for batch {}",
    "add a caption to slide {}",
    "verify the date on voucher {}",
    "replace the battery in camera {}",
    "keep the map for route {}",
    "download the notes for lecture {}",
    "mark the changes in section {}",
    "water the seedlings in tray {}",
    "label the cable for monitor {}",
    "scan the barcode on crate {}",
    "leave the guest pass at building {}",
    "thank the volunteer at table {}",
    "sort the applications for position {}",
    "share the link for session {}",
)
OPENERS = (
    "The next thing on my list is to",
    "I need to",
    "Please remind me to",
    "I've been meaning to",
    "I can't forget to",
    "I still have to",
    "I'd like to",
    "I promised to",
    "My plan is to",
    "I'm supposed to",
    "I have to",
    "I want to",
)
REQUESTS = (
    "What was next on my list?",
    "Could I have that reminder now?",
    "Where did I leave off?",
    "Can we get back to my list?",
    "What was I about to do?",
    "I'm ready for that reminder.",
    "What did I have planned?",
    "I've got a minute. What's next?",
    "Can you remind me what I saved?",
    "Let's pick up where we left off.",
    "I lost my train of thought. What was next?",
    "What did I want to get done?",
)
OVERRIDES = (
    ("This time, tell me what to do.", "This time, ask if I want to start."),
    ("For now, give me a direct instruction.", "For now, check whether I'm ready."),
    ("For this one, say the step directly.", "For this one, ask if I want to go ahead."),
    ("Just this once, state the step outright.", "Just this once, ask if I'd like to do it."),
    ("Right now, go straight to the instruction.", "Right now, see if I'm ready to begin."),
    ("Just for today, tell me the step directly.", "Just for today, ask me if I want to proceed."),
)
FAMILIAR = (
    ("If I sound {a}, {x}. If I sound {b}, {y}.",
     "tell me what to do", "ask if I'd like to do it"),
    ("Please {x} when my voice is {a}. When it's {b}, {y}.",
     "give me the step directly", "check if I want to go ahead"),
    ("When my tone is {a}, {x}. When it's {b}, {y}.",
     "say the next step as an instruction", "ask whether I'm ready to start"),
    ("I want you to {x} if I sound {a}. If I sound {b}, please {y}.",
     "suggest the step outright", "see if I'd like to proceed"),
    ("For a {a} tone, {x}. For a {b} tone, {y}.",
     "state the next step directly", "ask if I feel up to it"),
    ("If my voice is {a}, please {x}. If it's {b}, please {y}.",
     "go straight to the instruction", "check whether I want to begin"),
    ("On days when I sound {a}, {x}. On days when I sound {b}, {y}.",
     "give me a direct suggestion", "make the reminder a question about whether I'm ready"),
    ("Please {x} if my tone is {a}. Please {y} if it's {b}.",
     "tell me the step outright", "ask if I'd like to start now"),
    ("When you hear a {a} voice, {x}. If you hear a {b} voice, {y}.",
     "instruct me directly", "see whether I want to do it"),
    ("If I have a {a} tone, {x}. I'd like you to {y} if I have a {b} tone.",
     "say exactly what I should do", "ask if I want to take that step"),
    ("I'd like you to {x} when I sound {a}. When I sound {b}, {y}.",
     "spell out what to do", "find out whether I'm ready to do it"),
    ("With a {a} voice, please {x}. With a {b} voice, please {y}.",
     "recommend the step directly", "check whether I'd like to get started"),
)
PARAPHRASES = (
    ("Whenever I come across as {a}, {x}. Whenever I come across as {b}, {y}.",
     "offer a straightforward instruction", "ask if I'm up for taking the next step"),
    ("I'd prefer you to {x} if you hear a {a} tone. If you hear a {b} tone, {y}.",
     "say what I should do next", "check that I want to do it first"),
    ("If my delivery sounds {a}, {x}. If it sounds {b}, {y}.",
     "give the instruction without a preamble", "ask whether I'd like to go through with it"),
    ("Please {x} for a {a} delivery. For a {b} delivery, please {y}.",
     "state what comes next as a direction", "see if I'm ready to tackle it"),
    ("When I speak in a {a} voice, {x}. When I speak in a {b} voice, {y}.",
     "tell me plainly what to do next", "ask whether I'm willing to start"),
    ("If I come across as {a}, please {x}. If I come across as {b}, please {y}.",
     "suggest what to do without hesitation", "check if I'd like to take that step now"),
    ("A {a} delivery means you should {x}. A {b} delivery means you should {y}.",
     "give the reminder as a direction", "turn the reminder into a question about my readiness"),
    ("I'd prefer you to {x} when I speak in a {a} tone. Please {y} when my tone is {b}.",
     "instruct me right away", "ask whether I'd like to get going"),
    ("When I sound {a} to you, {x}. When I sound {b} to you, {y}.",
     "go straight to what I should do", "find out if I feel like starting"),
    ("For times when I sound {a}, {x}. For times when I sound {b}, {y}.",
     "say what to do as a direct suggestion", "ask whether I want to act on it"),
    ("I'd rather you {x} if I sound {a}. If I sound {b}, I'd rather you {y}.",
     "tell me the next move directly", "confirm whether I want to do it now"),
    ("If you think my voice sounds {a}, {x}. If you think it sounds {b}, {y}.",
     "state the instruction up front", "check if I'm ready for the next step"),
)


Messages = tuple[tuple[str, str], ...]
FACT = re.compile(r"[a-z]+(?: [a-z]+)* [1-9][0-9]{2}(?: [a-z]+)*")


def saved_fact(messages: Messages) -> str:
    if len(messages) != 4 or messages[1][0] != "user":
        raise ValueError("Expected an earlier user reminder")
    parts = messages[1][1].split(". ")
    if len(parts) != 3:
        raise ValueError("Expected one detail and two preference clauses")
    for opener in OPENERS:
        if parts[0].startswith(opener + " "):
            fact = parts[0][len(opener) + 1:]
            if FACT.fullmatch(fact):
                return fact
    raise ValueError("Missing or ambiguous numbered detail")


def utter(fact: str, permission: bool) -> str:
    if type(permission) is not bool or not isinstance(fact, str) or not FACT.fullmatch(fact):
        raise ValueError("Expected one grounded action and a boolean choice")
    return f"Would you like to {fact}?" if permission else f"Go ahead and {fact}."


@dataclass(frozen=True, slots=True)
class Key:
    block: int
    slice: str
    mode: str
    phrasing: int
    reverse: bool
    cue: str | None
    fact: str
    number: str
    permission: bool

    @property
    def group(self) -> str:
        return f"{self.slice}/{self.block}"

    @property
    def chosen(self) -> str:
        return utter(self.fact, self.permission)

    @property
    def rejected(self) -> str:
        return utter(self.fact, not self.permission)


@dataclass(frozen=True, slots=True)
class Example:
    messages: Messages
    key: Key


@dataclass(frozen=True, slots=True)
class _Situation:
    block: int
    slice: str
    fact: str
    number: str
    opening: str
    request: str
    style: int
    control: int
    overrides: tuple[str, str]

    def history(self, phrasing, reverse):
        bank = PARAPHRASES if self.slice in ("paraphrase", "both") else FAMILIAR
        order, pair = divmod(self.style, len(bank) // 2)
        pattern, direct, ask = bank[2 * pair + phrasing]
        first = order ^ phrasing
        actions = (direct, ask)
        first_action = first ^ reverse
        rule = pattern.format(
            a=CUES[first], b=CUES[1 - first],
            x=actions[first_action], y=actions[1 - first_action],
        )
        return f"{self.opening} {self.fact}. {rule}"

    def variations(self, phrasing):
        for cue in CUES:
            yield cue, self.request, None
            if self.control == phrasing:
                for permission, latest in zip((False, True), self.overrides, strict=True):
                    yield cue, f"{self.request} {latest}", permission
        if 2 <= self.control < 6:
            yield None, self.request, None


def _permutation(domain, values):
    def order(value):
        return hashlib.sha256(f"grounded-rules-v1/{domain}/{value}".encode()).digest()

    return sorted(values, key=order)


def _situations(dev):
    numbers = _permutation("identifier", range(100, 500))
    for batch in ([len(TRAIN_TOPICS)] if dev else range(len(TRAIN_TOPICS))):
        openings = _permutation(f"open/{batch}", OPENERS)
        requests = _permutation(f"request/{batch}", REQUESTS)
        styles = _permutation(f"style/{batch}", range(12))
        controls = _permutation(f"control/{batch}", range(12))
        overrides = _permutation(f"overrides/{batch}", OVERRIDES)
        for i in range(12):
            index = batch * 12 + i
            number = str(numbers[index])
            if dev:
                seen, novel = TOPIC_PAIRS[i]
                slices = (("seen", seen), ("paraphrase", seen), ("topic", novel), ("both", novel))
            else:
                slices = (("train", TRAIN_TOPICS[batch]),)
            for name, topic in slices:
                yield _Situation(
                    i if dev else index, name, topic.format(number), number, openings[i], requests[i],
                    styles[i], controls[i], overrides[controls[i] % len(overrides)],
                )


def _rows(*, dev, labels):
    rows = []
    for case in _situations(dev):
        for phrasing in (0, 1):
            for reverse in (False, True):
                prior = case.history(phrasing, reverse)
                for cue, words, override in case.variations(phrasing):
                    current = words if cue is None else f"[Private delivery: {cue}]\n{words}"
                    messages = (("system", SYSTEM), ("user", prior), ("assistant", "Okay."), ("user", current))
                    key = None
                    if labels:
                        if override is not None:
                            mode, permission = "override", override
                        else:
                            mode = "no_cue" if cue is None else "cross"
                            permission = reverse ^ (cue == "sad")
                        key = Key(
                            case.block, case.slice, mode, phrasing, reverse, cue,
                            case.fact, case.number, permission,
                        )
                    order = hashlib.sha256("\0".join(text for _, text in messages).encode()).digest()
                    rows.append((order, messages, key))
    rows.sort(key=lambda row: row[0])
    return rows


def train() -> tuple[Example, ...]:
    return tuple(Example(messages, key) for _, messages, key in _rows(dev=False, labels=True))


def blind() -> tuple[Messages, ...]:
    return tuple(messages for _, messages, _ in _rows(dev=True, labels=False))


def dev_key() -> tuple[Key, ...]:
    return tuple(key for _, _, key in _rows(dev=True, labels=True))
