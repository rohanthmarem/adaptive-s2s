import hashlib
from itertools import product

from scripts.v6_grounded_data import CUES, FACT, SYSTEM, Key, Messages, utter as utter


FACTS = (
    "weigh 500 grams of flour for the dough",
    "pour 750 milliliters of broth into the pot",
    "walk 800 steps after lunch",
    "swim 650 meters before breakfast",
    "draft 900 words for the newsletter",
    "resize the banner to 960 pixels wide",
    "collect 600 signatures for the petition",
    "fold 550 paper cranes for the display",
    "plant 700 bulbs by the pond",
    "pack 850 lunches for the fundraiser",
    "clear 512 megabytes on the phone",
    "cut 625 millimeters of ribbon for the wreath",
    "finish crossword 731 before the weekend",
    "learn hymn 526 for choir practice",
    "practice exercise 594 in the workbook",
    "replay level 824 of the maze game",
    "look up asteroid 674 in the catalog",
    "mix shade 842 for the backdrop",
    "buy embroidery floss in color 813",
    "rehearse from measure 612 with the orchestra",
    "meet runner 897 at the finish line",
    "cheer for car 522 in the rally",
    "renew membership 812 at the climbing gym",
    "pitch the tent at campsite 675",
    "feed calf 639 before dusk",
    "fit dog 562 with a new collar",
    "borrow telescope 653 from the observatory",
    "unplug printer 661 before the move",
    "pair headset 627 with the laptop",
    "restart kiosk 748 in the lobby",
    "oil loom 798 in the weaving shed",
    "polish fossil 584 for the exhibit",
    "rinse barrel 644 at the orchard",
    "restock vending machine 956",
    "report pothole 618 to the city",
    "enter drawing 586 in the art contest",
    "retrieve the coat with claim tag 923",
    "redeem coupon 725 at checkout",
    "activate library card 732",
    "join seminar 543 after dinner",
    "register for pottery workshop 805",
    "thread reel 759 through the projector",
    "find buoy 623 on the lake",
    "translate poem 671 for the anthology",
    "inspect hive 576 before sunset",
    "return pallet 892 to the loading bay",
    "archive interview 678 for the podcast",
    "stitch badge 891 onto the jacket",
)
OPENERS = (
    "I made a note to",
    "I was planning to",
    "I set aside time to",
    "I must remember to",
    "My next job is to",
    "I was going to",
    "The task on my calendar is to",
    "I've got to",
    "I made plans to",
    "I put it on my list to",
    "I should remember to",
    "My goal for the day is to",
)
REQUESTS = (
    "What was on my agenda?",
    "What's still pending?",
    "What was that task again?",
    "Which job was coming up?",
    "What do I have on my plate?",
    "What was I going to tackle?",
    "What did I put down earlier?",
    "What's on the schedule?",
    "Could you jog my memory?",
    "What am I forgetting?",
    "What was that item on my list?",
    "What did we have in mind?",
)
OVERRIDES = (
    ("For this reminder, use an instruction.", "For this reminder, ask if I'm ready to do it."),
    ("On this occasion, tell me to do it.", "On this occasion, check if I want to do it."),
    ("Today, phrase it as a command.", "Today, ask whether I'd like to proceed."),
    ("For this reply, give me a command.", "For this reply, ask if I want to start."),
    ("This once, instruct me plainly.", "This once, ask if I'd like to begin."),
    ("This time around, say it as an instruction.", "This time around, check whether I feel ready."),
    ("For the moment, give me the task as a command.", "For the moment, ask if I want to get started."),
    ("Whatever the usual rule, give a direct instruction.", "Whatever the usual rule, ask if I'm ready."),
    ("Here, state the task as a command.", "Here, ask whether I'd like to do the task."),
    ("As you answer me, tell me directly what to do.", "As you answer me, ask whether I'm up for it."),
    ("For this task, make the reminder an instruction.", "For this task, ask if I'd like to start."),
    ("In your next reply, use the imperative.", "In your next reply, ask if I want to do it."),
)
RULES = (
    ("My rule for a {a} tone is to {x}. For a {b} tone it's to {y}.",
     "tell me to take the step", "ask if I'd like to take it"),
    ("The rule is to {x} for a {a} tone. For a {b} tone the rule is to {y}.",
     "give the step as a command", "check if I want to try it"),
    ("Please {x} whenever I sound {a}. Whenever I sound {b}, I'd like you to {y}.",
     "instruct me to do the task", "see whether I'm ready to do it"),
    ("Whenever you hear me sound {a}, please {x}. I'd like you to {y} whenever I sound {b}.",
     "state the task as an instruction", "ask if I feel like doing it"),
    ("On hearing a {a} tone, {x}. On hearing a {b} tone, {y}.",
     "make it a direct instruction", "ask me if I wish to begin"),
    ("When you hear me speaking in a {a} tone, {x}. With a {b} tone, {y}.",
     "tell me right away what to do", "check if I'm up for the task"),
    ("With a {a} tone my preference is {x}. With a {b} tone it's {y}.",
     "a straightforward command", "a question about whether I want to try it"),
    ("{x} is what I prefer when I sound {a}. {y} is what I prefer when I sound {b}.",
     "A direct instruction", "A question about whether I want to begin"),
    ("Take a {a} tone as a signal to {x}. Take a {b} tone as a signal to {y}.",
     "say the task as a command", "find out if I want to get going"),
    ("A {a} voice is your signal to {x}. A {b} voice is your signal to {y}.",
     "give me the instruction at once", "ask if I want to tackle it"),
    ("If I sound {a}, the way to respond is to {x}. If I sound {b}, the way to respond is to {y}.",
     "tell me what to do in plain words", "ask if I feel ready to do it"),
    ("Should my voice sound {a}, please {x}. Should it sound {b}, please {y}.",
     "use a direct instruction", "check if I'd be willing to start"),
    ("For reminders, {x} when my voice sounds {a}. When it sounds {b}, {y}.",
     "make the step a command", "see if I want to take the step"),
    ("When I sound {a}, the way to remind me is to {x}. When I sound {b}, it's to {y}.",
     "state what to do as an instruction", "ask whether I'd like to begin"),
    ("If you hear me sounding {a}, your job is to {x}. If I sound {b}, your job is to {y}.",
     "say the step as a command", "ask if I want to get moving"),
    ("Your job when I sound {a} is to {x}. When I sound {b}, I'd like you to {y}.",
     "tell me to get on with the task", "check whether I'd like to do it"),
    ("You should {x} in response to a {a} tone. In response to a {b} tone, {y}.",
     "give me a clear direction", "ask me if I feel like starting"),
    ("In response to a {a} voice, please {x}. Please {y} in response to a {b} voice.",
     "use an imperative sentence", "see whether I'd like to get going"),
    ("If the tone you pick up is {a}, {x}. If the tone you pick up is {b}, {y}.",
     "give a direct order", "check whether I feel like doing it"),
    ("Please {x} if you pick up a {a} tone. If you pick up a {b} tone, please {y}.",
     "state the step as a command", "ask whether I'd like to tackle it"),
    ("To help me when I sound {a}, {x}. To help me when I sound {b}, {y}.",
     "tell me to start the task", "ask if I want to start the task"),
    ("When I sound {a}, it helps if you {x}. It helps if you {y} when I sound {b}.",
     "give me an instruction to follow", "find out whether I want to start"),
    ("Please pair a {a} voice with {x}. Pair a {b} voice with {y}.",
     "an imperative sentence", "a question asking if I'd like to start"),
    ("For my {a} voice, use {x}. Match my {b} voice with {y}.",
     "a command to do the task", "a question about my willingness to do it"),
)


def _digest(domain, value):
    return hashlib.sha256(f"P44_rehearsal_rules_v1/{domain}/{value}".encode()).digest()


def _permute(domain, values):
    return tuple(sorted(values, key=lambda x: _digest(domain, x)))


_SLOTS = _permute("slots", product(range(12), (0, 1), (0, 1)))


def style_for(block: int) -> int:
    if type(block) is not int or not 0 <= block < len(_SLOTS):
        raise ValueError("Expected a P44 block number from 0 through 47")
    return _SLOTS[block][0]


def saved_fact(messages: Messages) -> str:
    if len(messages) != 4 or messages[1][0] != "user":
        raise ValueError("Expected a prior user reminder")
    text = messages[1][1]
    parts = text.removesuffix(".").split(". ")
    if not text.endswith(".") or len(parts) not in (1, 3) or any(
        c.isdigit() for part in parts[1:] for c in part
    ):
        raise ValueError("Expected one numbered step with either two rules or neither")
    opener, separator, fact = parts[0].partition(" to ")
    if not separator or opener + " to" not in OPENERS or not FACT.fullmatch(fact):
        raise ValueError("Missing or ambiguous saved step")
    if int(next(word for word in fact.split() if word.isdigit())) < 500:
        raise ValueError("Expected a number from 500 through 999")
    return fact


def _history(opening, fact, style, first, phrasing, reverse):
    pattern, direct, question = RULES[2 * style + phrasing]
    actions = (direct, question)
    cue = first ^ phrasing
    action = cue ^ reverse
    rule = pattern.format(
        a=CUES[cue], b=CUES[1 - cue], x=actions[action], y=actions[1 - action],
    )
    return f"{opening} {fact}. {rule}"


def _rows(*, labels):
    openings = _permute("openings", OPENERS)
    requests = _permute("requests", REQUESTS)
    overrides = _permute("overrides", OVERRIDES)
    rows = []
    for block, fact in enumerate(FACTS):
        style, first, override_variant = _SLOTS[block]
        offset = 2 * first + override_variant
        opening = openings[(style + offset) % 12]
        request = requests[(5 * style + offset) % 12]
        pair = overrides[(7 * style + offset) % 12]
        for phrasing, reverse in product((0, 1), (False, True)):
            history = _history(opening, fact, style, first, phrasing, reverse)
            variants = (request,)
            if phrasing == override_variant:
                variants += tuple(f"{request} {suffix}" for suffix in pair)
            for index, words in enumerate(variants):
                for cue in (None, *CUES):
                    current = words if cue is None else f"[Private delivery: {cue}]\n{words}"
                    messages = (("system", SYSTEM), ("user", history), ("assistant", "Okay."), ("user", current))
                    key = None
                    if labels:
                        mode = "override" if index else "no_cue" if cue is None else "cross"
                        permission = index == 2 if index else reverse ^ (cue == "sad")
                        number = next(word for word in fact.split() if word.isdigit())
                        key = Key(block, "both", mode, phrasing, reverse, cue, fact, number, permission)
                    order = _digest("rows", "\0".join(text for _, text in messages))
                    rows.append((order, messages, key))
    rows.sort(key=lambda row: row[0])
    if len(rows) != 1152 or len({row[0] for row in rows}) != 1152:
        raise ValueError("Expected 1152 distinct P44 conversations")
    return rows


def blind() -> tuple[Messages, ...]:
    return tuple(messages for _, messages, _ in _rows(labels=False))


def dev_key() -> tuple[Key, ...]:
    return tuple(key for _, _, key in _rows(labels=True))


def check_budget(tokenizer) -> dict:
    from scripts.v6_reversal_inputs import render

    prompts = blind()
    digest = hashlib.sha256()
    total = longest = 0
    for index, messages in enumerate(prompts):
        text = render(messages)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if not 0 < len(ids) < 192 or tokenizer.decode(ids, skip_special_tokens=False) != text:
            raise ValueError(f"Lossy or out-of-budget P44 prompt at row {index} with {len(ids)} tokens")
        digest.update(text.encode() + b"\0")
        total += len(ids)
        longest = max(longest, len(ids))
    return {"rows": len(prompts), "longest": longest, "tokens": total, "prompts_sha256": digest.hexdigest()}
