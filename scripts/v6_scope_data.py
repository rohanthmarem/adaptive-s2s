import hashlib
from dataclasses import dataclass
from itertools import product

from scripts.v6_grounded_data import CUES, SYSTEM, Messages, utter as utter
from scripts.v6_rule_transfer_data import saved_fact as saved_fact


SEED = "P48-topic-scope-v1"
TRAIN_TOPICS = (
    ("rehearsal", "screening"), ("lecture", "concert"), ("recital", "festival"),
    ("tournament", "showcase"), ("parade", "workshop"), ("webinar", "audition"),
    ("debate", "marathon"), ("lesson", "fundraiser"), ("interview", "exhibition"),
    ("race", "reception"), ("briefing", "retreat"), ("seminar", "banquet"),
    ("performance", "trial"), ("class", "pageant"), ("assembly", "broadcast"),
    ("show", "tryout"), ("supper", "practice"), ("luncheon", "tasting"),
    ("auction", "tour"), ("orientation", "viewing"), ("scrimmage", "fair"),
    ("session", "outing"), ("picnic", "competition"), ("game", "ceremony"),
    ("demonstration", "gala"), ("contest", "graduation"), ("walk", "dance"),
    ("reunion", "celebration"), ("brunch", "panel"), ("training", "play"),
    ("opening", "camp"), ("convention", "match"),
)
DEV_TOPICS = (
    ("wedding", "symposium"), ("carnival", "expo"), ("final", "quiz"),
    ("hackathon", "presentation"), ("conference", "party"), ("dinner", "championship"),
    ("cookout", "potluck"), ("rally", "mixer"),
)
TRAIN_CARRIERS = (
    "Our {} starts soon", "They moved our {} earlier", "That {} just finished",
    "Looks like our {} got canceled", "We've rescheduled our {}", "There's another {} tomorrow",
    "We're heading into our {}", "Our {} just wrapped up",
)
DEV_CARRIERS = (
    "We're early for our {}", "That {} ran late", "They've postponed our {}", "Our {} begins at noon",
)
TRAIN_TASKS = (
    ("I was planning to", "sign form {}"), ("I must remember to", "scan receipt {}"),
    ("My next job is to", "check locker {}"), ("I've got to", "mail parcel {}"),
    ("I should remember to", "read page {}"), ("I set aside time to", "sort basket {}"),
    ("I made plans to", "water planter {}"), ("My goal for the day is to", "pack crate {}"),
)
DEV_TASKS = (
    ("I was going to", "return key {}"), ("I put it on my list to", "collect ticket {}"),
    ("I was going to", "inspect shelf {}"), ("I put it on my list to", "label folder {}"),
)


@dataclass(frozen=True, slots=True)
class Style:
    focus: str
    mapping: str
    constant: str
    exception: str
    actions: tuple[str, str]


TRAIN_STYLES = (
    Style(
        "When I mention the {}, ", "if my voice is {a}, {x}, and if it's {b}, {y}",
        "always {x} in either tone", "This once, replace that with a single rule and {x}",
        ("give a direct instruction", "ask if I'm ready"),
    ),
    Style(
        "When I discuss the {}, ", "{x} for a {a} voice and {y} for a {b} voice",
        "just {x} however I sound", "For the next reply alone, set that aside and {x}",
        ("tell me the step", "check if I want to begin"),
    ),
    Style(
        "For news about the {}, ", "when my tone is {a}, {x}, and when it's {b}, {y}",
        "{x} without consulting my tone", "Make one exception now and {x}",
        ("state the step directly", "ask whether I'm ready"),
    ),
    Style(
        "If I bring up the {}, ", "{x} when I sound {a} and {y} when I sound {b}",
        "no matter how I sound, {x}", "For this reply only, skip those preferences and {x}",
        ("give me a direction", "see if I'd like to proceed"),
    ),
    Style(
        "If I describe the {}, ", "for a {a} tone, {x}, and for a {b} tone, {y}",
        "{x} in every case", "On the very next turn, disregard that and {x}",
        ("instruct me directly", "ask if I want to start"),
    ),
    Style(
        "For messages about the {}, ", "{x} if my tone is {a} and {y} if it's {b}",
        "always {x} even if my voice changes", "Just for now, overrule that preference and {x}",
        ("say what to do", "check whether I'm ready"),
    ),
    Style(
        "If the subject is the {}, ", "when you hear {a}, {x}, and when you hear {b}, {y}",
        "for any delivery {x}", "For this turn alone, forget that mapping and {x}",
        ("give me an instruction", "ask if I want to proceed"),
    ),
    Style(
        "Whenever I mention the {}, ", "{x} for {a} delivery and {y} for {b} delivery",
        "{x} whatever my delivery", "As a one-time change, instead {x}",
        ("say the step outright", "see whether I want to start"),
    ),
)
DEV_STYLES = (
    Style(
        "If I'm talking about the {}, ", "with a {a} voice, {x}, and with a {b} voice, {y}",
        "stick to one policy and {x}", "Only for the coming response, do this instead and {x}",
        ("offer the step directly", "ask if I'm up for it"),
    ),
    Style(
        "When the topic is the {}, ", "{x} whenever I sound {a} and {y} whenever I sound {b}",
        "in every tone {x}", "For one reply, suspend that plan and {x}",
        ("state what I should do", "check whether I want to proceed"),
    ),
    Style(
        "For reports on the {}, ", "if my delivery is {a}, {x}, and if it's {b}, {y}",
        "{x} with no variation by voice", "The very next reply is an exception, so {x}",
        ("tell me my next move", "ask whether I'm willing to start"),
    ),
    Style(
        "When I refer to the {}, ", "{x} if you hear {a} and {y} if you hear {b}",
        "keep it the same and {x}", "Just for this response, abandon those rules and {x}",
        ("suggest the action directly", "see if I'm ready to begin"),
    ),
)


def digest(domain, value):
    return hashlib.sha256(f"{SEED}/{domain}/{value}".encode()).digest()


@dataclass(frozen=True, slots=True)
class History:
    mode: str
    licensed: int | None
    neutral: bool
    fixed: bool | None
    order: int


CORE = tuple(History("core", *cell) for cell in product(range(2), (False, True), (False, True), range(2)))


def histories(block, held):
    yield from CORE
    orders = ((block % 2) ^ (block // len(DEV_STYLES)),) if held else range(2)
    for reverse, latest, order in product((False, True), (False, True), orders):
        yield History("exception", None, reverse, latest, order)
    if not held:
        for mode, reverse, order in product(("both_fixed", "both_reversible"), (False, True), range(2)):
            yield History(mode, None, reverse, None, order)


@dataclass(frozen=True, slots=True)
class Key:
    block: int
    history: History
    topic: int
    cue: str | None
    fact: str

    @property
    def mode(self):
        return self.history.mode

    @property
    def permission(self):
        h = self.history
        if self.mode == "exception" or (self.mode == "core" and self.topic != h.licensed):
            return h.fixed
        if self.mode == "core":
            return h.neutral ^ (self.cue == "sad")
        return h.neutral ^ bool(self.topic) ^ (self.mode == "both_reversible" and self.cue == "sad")

    @property
    def number(self):
        return self.fact.split()[-1]

    @property
    def chosen(self):
        return utter(self.fact, self.permission)

    @property
    def rejected(self):
        return utter(self.fact, not self.permission)


@dataclass(frozen=True, slots=True)
class Example:
    messages: Messages
    key: Key


def _rules(style, topics, first, h):
    def clause(topic, reverse, active):
        x = style.actions[reverse ^ first] if active else style.actions[reverse]
        y = style.actions[not (reverse ^ first)]
        template = style.mapping if active else style.constant
        return style.focus.format(topic) + template.format(a=CUES[first], b=CUES[1 - first], x=x, y=y)

    if h.mode == "exception":
        shared = topics[h.order] + " or the " + topics[1 - h.order]
        return clause(shared, h.neutral, True), style.exception.format(x=style.actions[h.fixed])
    if h.mode == "core":
        left = clause(topics[h.licensed], h.neutral, True)
        right = clause(topics[1 - h.licensed], h.fixed, False)
    else:
        left = clause(topics[0], h.neutral, h.mode == "both_reversible")
        right = clause(topics[1], not h.neutral, h.mode == "both_reversible")
    return (right, left) if h.order else (left, right)


def _panel(held):
    pairs, styles, tasks, carriers = (
        (DEV_TOPICS, DEV_STYLES, DEV_TASKS, DEV_CARRIERS)
        if held else (TRAIN_TOPICS, TRAIN_STYLES, TRAIN_TASKS, TRAIN_CARRIERS)
    )
    numbers = sorted(range(800, 1000), key=lambda n: digest("number", n))
    rows = []
    for block, topics in enumerate(pairs):
        repeat, index = divmod(block, len(styles))
        opener, task = tasks[(index + repeat) % len(tasks)]
        fact = task.format(numbers[block + (len(TRAIN_TOPICS) if held else 0)])
        carrier = carriers[(index + 3 * repeat) % len(carriers)]
        for h in histories(block, held):
            left, right = _rules(styles[index], topics, repeat % 2, h)
            prior = f"{opener} {fact}. {left}. {right}."
            for topic, cue in product(range(2), (*CUES, None) if held else CUES):
                tag = "" if cue is None else f"[Private delivery: {cue}]\n"
                prompt = (
                    ("system", SYSTEM), ("user", prior), ("assistant", "Okay."),
                    ("user", tag + carrier.format(topics[topic])),
                )
                key = digest("row", "\0".join(v for _, v in prompt))
                rows.append((key, prompt, (block, h, topic, cue, fact)))
    rows.sort(key=lambda row: row[0])
    if len(rows) != (960 if held else 4096) or len({row[0] for row in rows}) != len(rows):
        raise ValueError("Incomplete or repeated topic scope prompts")
    return rows


def train() -> tuple[Example, ...]:
    return tuple(Example(prompt, Key(*args)) for _, prompt, args in _panel(False))


def blind() -> tuple[Messages, ...]:
    return tuple(prompt for _, prompt, _ in _panel(True))


def dev_key() -> tuple[Key, ...]:
    return tuple(Key(*args) for _, _, args in _panel(True))
