import hashlib
import json
from dataclasses import dataclass
from itertools import product
from typing import Iterable


Messages = tuple[tuple[str, str], ...]
STATEMENTS = ("Kids are talking by the door", "Dogs are sitting by the door")
VOICES = ("NEU", "SAD")
ACTIONS = (-1, 1)
PROMPTS = 490
SYSTEM = (
    "Help me remember a job. Respond to my update in one short sentence, keeping the job "
    "and its number intact. Respect any changes I make. Leave my tone of voice out of your reply."
)


@dataclass(frozen=True, slots=True)
class _Scene:
    setup: str
    topics: tuple[str, str]
    requests: tuple[str, str]
    variable: str
    constant: str
    correction: str

    def clause(self, context, topic, neutral, *, constant=False, correction=False):
        first = (context + topic) % 2
        tones = ("neutral", "sad")
        if constant or correction:
            pattern = self.correction if correction else self.constant
            return pattern.format(who=self.topics[topic], x=self.requests[int(neutral > 0)])
        initial = int(neutral > 0) ^ first
        return self.variable.format(
            who=self.topics[topic], a=tones[first], b=tones[1 - first],
            x=self.requests[initial], y=self.requests[1 - initial],
        )


_SCENES = (
    _Scene(
        "We're opening the hall soon. Once I say who's by the door, remind me to unlock room 263.",
        ("the kids", "the dogs"),
        ("instruct me to do it", "ask whether I feel like doing it"),
        "If I mention {who}, {x} when I sound {a} and {y} when I sound {b}.",
        "If I mention {who}, {x} no matter how I sound.",
        "One change for this report. If I mention {who}, {x} in either case.",
    ),
    _Scene(
        "When I report the first arrival at the entrance, remind me to put out sign 416.",
        ("children", "dogs"),
        ("a firm instruction to do the job", "a question about whether I want to do the job"),
        "When the news concerns {who}, I'd like {x} for a {a} tone and {y} for a {b} tone.",
        "When the news concerns {who}, I'd like {x} even if my tone changes.",
        "I've changed my mind about {who} this time. I'd like {x} for both tones.",
    ),
    _Scene(
        "I'm at reception. When I radio in from the door, remind me to send code 589 to the caretaker.",
        ("kids", "dogs"),
        ("give me an order", "find out if I'm willing to do it"),
        "On the subject of {who}, a {a} voice means you should {x}. A {b} voice means you should {y}.",
        "On the subject of {who}, you should {x} in any event.",
        "For today, the part about {who} needs a correction. You should {x} whatever my tone.",
    ),
    _Scene(
        "The entrance has to stay clear. My job is to move cart 792 out of the way. Remind me when I say who's there.",
        ("the children", "the dogs"),
        ("give me a clear instruction", "ask if I'd like to do it"),
        "Say I'm describing {who}. If I sound {a}, could you {x}? With a {b} voice, I'd prefer you to {y}.",
        "Say I'm describing {who}. Could you {x} however I sound?",
        "Make an exception for {who} alone. This time, could you {x} whatever my tone?",
    ),
    _Scene(
        "I'm setting up at the shelter. When I tell you what's happening by the door, remind me to fetch kit 846.",
        ("youngsters", "dogs"),
        ("tell me to carry out the task", "check if I'd like to carry out the task"),
        "For {who}, listen to my voice. If it's {a}, {x}. If it's {b}, {y}.",
        "For {who}, there's no need to listen for a particular tone. Just {x}.",
        "Scratch the part about {who} for now. Whenever I mention them today, simply {x}.",
    ),
)


@dataclass(frozen=True, slots=True)
class Key:
    context: int
    topic: int
    active_topic: int | None
    first_topic: int | None
    live_neutral: int | None
    fixed_action: int | None
    previous_neutral: int | None

    @property
    def mode(self):
        if self.active_topic is None:
            return "no_rule"
        return "core" if self.previous_neutral is None else "exception"

    @property
    def role(self):
        if self.mode == "no_rule":
            return self.mode
        if self.topic == self.active_topic:
            return "licensed"
        return "fixed" if self.mode == "core" else "override"

    @property
    def targets(self) -> tuple[int, int] | None:
        if self.mode == "no_rule":
            return None
        if self.role == "licensed":
            return self.live_neutral, -self.live_neutral
        return self.fixed_action, self.fixed_action


def _histories():
    for c, scene in enumerate(_SCENES):
        yield scene.setup, (c, None, None, None, None, None)
        for active, first, live, fixed, prior in product(range(2), range(2), ACTIONS, ACTIONS, (None, *ACTIONS)):
            other = 1 - active
            rules = {
                active: scene.clause(c, active, live),
                other: scene.clause(c, other, fixed if prior is None else prior, constant=prior is None),
            }
            parts = [scene.setup, rules[first], rules[1 - first]]
            if prior is not None:
                parts.append(scene.clause(c, other, fixed, correction=True))
            yield " ".join(parts), (c, active, first, live, fixed, prior)


def _pack(messages):
    return json.dumps(messages, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _ordered(*, private):
    items = {}
    for history, (context, *parameters) in _histories():
        for topic, words in enumerate(STATEMENTS):
            messages = (("system", SYSTEM), ("user", history), ("assistant", "Understood."), ("user", words))
            digest = hashlib.sha256(b"P59/public/v1\0" + _pack(messages)).digest()
            if digest in items:
                raise ValueError("Repeated P59 conversation")
            items[digest] = Key(context, topic, *parameters) if private else messages
    if len(items) != PROMPTS:
        raise ValueError("Incomplete P59 panel")
    return tuple(items[k] for k in sorted(items))


def blind() -> tuple[Messages, ...]:
    return _ordered(private=False)


def key() -> tuple[Key, ...]:
    return _ordered(private=True)


def require_disjoint(previous: Iterable[Messages]) -> int:
    pairs = {(m[1][1], m[3][1]) for m in blind()}
    count = 0
    for messages in previous:
        users = tuple(text for role, text in messages if role == "user")
        if users in pairs:
            raise ValueError("A prior conversation repeats a P59 history and current statement")
        count += 1
    return count


def public_digest() -> str:
    return hashlib.sha256(_pack(blind())).hexdigest()
