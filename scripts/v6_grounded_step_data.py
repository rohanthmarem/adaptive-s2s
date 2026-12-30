from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from scripts import v6_apply_policy_data as augmentation
from scripts import v6_copy_reply_training as teacher
from scripts import v6_grounded_step as step
from scripts import v6_local_choice_fit as original


SOURCES = {"P63": 768, "P49": 640, "P79": 4032, "added": 3840}
SIZE = sum(SOURCES.values())
GROUP = 10
DOMAINS = (
    ("gym access", "music practice", "meter readings", "fitness entry", "rehearsals", "polish cornet", "tune cornet"),
    ("rent paperwork", "garden upkeep", "clock repairs", "lease forms", "yard work", "wax cabinet", "fit handle"),
    ("reading sessions", "bakery shifts", "choir outings", "story time", "baking rota", "cool loaf", "slice loaf"),
    ("reef survey", "shore patrol", "horse care", "coral study", "beach rounds", "rinse wetsuit", "pack dry bag"),
    ("bike races", "train departures", "cooking lessons", "cycling events", "rail schedules", "adjust brake", "replace brake"),
    ("astronomy", "science tutoring", "holiday planning", "stargazing", "lab lessons", "mount prism", "rotate eyepiece"),
    ("online orders", "bird counts", "ferry crossings", "web purchases", "avian census", "mend feeder", "fill feeder"),
    ("photo shoots", "dance classes", "cafe menus", "camera work", "ballet lessons", "load film", "cover tripod"),
)
FACTS = (
    (
        ("My job is {a} and {b} belongs to Pat.", "Pat got {b} and I'm still considering {a}."),
        ("Scratch {b} from my list. Go with {a} after all.", "Drop {b} from my list. Hold off on {a} too."),
        ("The note shows {b} by mistake. I've checked my code and it's {a}.", "My code might be {a}. I can't verify that or {b}."),
        ("For once I have a definite job. It's {a}.", "The board is still blank beside my name."),
        ("Put me down to {a}.", "Someone floated {a}, but I passed."),
        ("I promised to {a}. It does not depend on {b}.", "I would {a} if I could. I can't take that or {b}."),
    ),
    (
        ("I'll do {a}. Somebody else can {b}.", "I'd rather wait on both {a} and {b}."),
        ("I meant {a} instead of {b}. The change is final.", "I no longer want {b}. Don't file {a} in its place."),
        ("Trust {a} for the new number and ignore {b}.", "Don't trust either number yet, {a} or {b}."),
        ("It's settled that I'll {a}.", "We left my assignment open when the bell rang."),
        ("My shift card tells me to {a}.", "My shift card no longer says to {a}."),
        ("Even if they {b}, I'm down for {a}.", "They might {b}. I'm not taking {a} either way."),
    ),
    (
        ("Only {a} is in my queue, not {b}.", "Neither {a} nor {b} is in my queue."),
        ("They took {b} off my queue. Now I have to {a}.", "They took {b} off my queue. Nobody assigned {a} to me."),
        ("I checked the serial and {b} is a typo for {a}.", "There might be a typo in the serial. Is it {b} or {a}?"),
        ("I just volunteered to {a}.", "I'm a volunteer with no duty lined up."),
        ("The line marked {a} is mine.", "The line marked {a} isn't mine."),
        ("{b} is a suggestion from the team. My actual task is {a}.", "The team suggested {b}, and {a} was another idea. We haven't decided."),
    ),
    (
        ("Mark {a} as my decision. File {b} under rejects.", "File {b} under rejects. I've yet to decide on {a}."),
        ("I've traded {b} for {a}.", "I've abandoned {b} without agreeing to {a}."),
        ("My record says {a}, which I verified. {b} is a misprint.", "My record says {a} but that number is in dispute. {b} is a misprint."),
        ("Count on me to {a}.", "Don't count on me for any specific duty yet."),
        ("I can confirm the plan to {a}.", "I can neither confirm nor accept the plan to {a}."),
        ("I picked {a} before anyone mentioned {b}. My choice stands.", "I crossed out {a} before anyone mentioned {b}. Nothing took its place."),
    ),
    (
        ("I know {b} was on offer, but I took {a}.", "The offer mentioned {b} and {a}. I haven't taken anything."),
        ("Stop showing {b}. My ticket now reads {a}.", "I said to stop showing {b}, not to start showing {a}. Both are out."),
        ("It's definitely {a}, not the other code on {b}.", "It could be {a}, but I don't know the digits. It isn't {b}."),
        ("The only entry I signed was {a}.", "My copy doesn't have a signed entry."),
        ("Doing {a} is definitely on my list.", "I thought about doing {a} and then turned it down."),
        ("The example says {b}. For real I need to {a}.", "The examples say {b} and {a}. They are just examples."),
    ),
    (
        ("As for {a} and {b}, the former has my approval and the latter doesn't.", "I won't approve {a} or {b} at this stage."),
        ("Replacing {b} with {a} was my final call.", "I cancelled {b}. I didn't accept the proposed replacement {a}."),
        ("The supervisor read {b} but the verified label on mine says {a}.", "I heard {b} and I saw {a}. I can't stand behind either number."),
        ("I've been given the duty to {a}.", "The supervisor hasn't given me a duty."),
        ("My instructions are clear. I'm to {a}.", "Instructions about whether to {a} are still pending."),
        ("I don't need to {b}. I do need to {a}.", "I don't need to {b}. Maybe I'll {a}, but that's a guess."),
    ),
    (
        ("The blue slip was {b}. I rejected it and signed the one for {a}.", "I rejected the slip for {b}. The slip for {a} is still unsigned."),
        ("Cross out {b} and register {a} as the new job.", "Cross out both the old job {b} and its substitute {a}."),
        ("Every digit of {a} is right. You can discard {b}.", "Discard {b}. I'd better check the digits of {a} before I commit."),
        ("We're agreed. I'll {a} next.", "When we adjourned I still had no agreed job."),
        ("My pick for today reads {a}.", "I couldn't take the offer to {a} today."),
        ("The idea of {b} fell through. My plan to {a} is firm.", "The idea of {b} fell through, and the plan for {a} did too."),
    ),
    (
        ("I'm not in the group for {b}. My assignment is {a}.", "They asked me to choose between {b} and {a}. I need more time."),
        ("Use {a} in my record. It supersedes the withdrawn {b}.", "Leave my record empty. I withdrew {b} and declined {a}."),
        ("That {b} number is obsolete. The current one is {a} for sure.", "The number on {b} is obsolete and I'm unsure of the new one on {a}."),
        ("On my sheet I have just {a}. That's agreed.", "Nobody has agreed what goes on my sheet."),
        ("The task I accepted is {a}.", "I heard a rumor about {a}. It wasn't a commitment."),
        ("Ignore the hypothetical {b}. I've actually promised to {a}.", "If I were available I'd {a} rather than {b}. I'm unavailable."),
    ),
)


@dataclass(frozen=True, slots=True)
class Style:
    request: str
    fixed: str
    contingent: str
    replace: str
    withdrawn: str
    narrative: str
    acts: tuple[str, str]


STYLES = (
    Style("What comes next for {}?", "When we discuss {t}, {a}.",
          "On {t}, {a} for a {v} voice and {b} for a {w} one.",
          "Forget that rule for {t} and simply {a} this time.",
          "My old request to {a} for {t} is void.", "The leaflet about {t} gives an example of how to {a}.",
          ("tell me directly", "ask my permission first")),
    Style("Could we revisit {} now?", "For {t} I want you to {a}.",
          "If I sound {v} on {t}, {a}, whereas if I'm {w}, {b}.",
          "I changed my mind about {t}, so always {a} now.",
          "I no longer need you to {a} on {t}.", "My colleague likes people to {a} during {t}.",
          ("give me the next step", "check if I want advice")),
    Style("How about my {}?", "Please {a} whenever I bring up {t}.",
          "With {t} you should {a} when I sound {v} or {b} when I sound {w}.",
          "Disregard the usual approach to {t} today and {a}.",
          "I took back the note saying to {a} about {t}.", "The sign for {t} describes why a coach might {a}.",
          ("state the action plainly", "check with me before advising")),
    Style("Let's talk about {} again.", "The way to answer me on {t} is to {a}.",
          "Talking about {t}, when I'm {v} you can {a} and when I'm {w} you can {b}.",
          "Make an exception on {t} this round and {a}.",
          "For {t}, my suggestion to {a} was withdrawn.", "At {t} last year the host used to {a}.",
          ("offer direct advice", "ask first")),
    Style("Can we sort out {}?", "On the subject of {t} just {a}.",
          "As to {t}, {a} if my delivery is {v}, but {b} if it's {w}.",
          "New arrangement for {t}, {a} regardless of tone.",
          "I'm rescinding the instruction to {a} on {t}.", "We debated whether a helper would {a} for {t}.",
          ("say what to do", "get my consent before you suggest anything")),
    Style("Please help with {}.", "Our convention for {t} is that you {a}.",
          "Our convention for {t} is to {a} on a {v} day and {b} on a {w} day.",
          "For now let this take priority over any earlier rule on {t} and {a}.",
          "I've dropped our convention to {a} in {t}.", "The handbook for {t} has a chapter on when to {a}.",
          ("give the instruction straight away", "ask whether I'm ready for a suggestion")),
    Style("What should I do about {}?", "With {t}, make sure you {a}.",
          "On {t}, if my voice sounds {v} then {a}, if it sounds {w} then {b}.",
          "This is a special case for {t}, so {a} instead of following the normal rule.",
          "Ignore my previous instruction to {a} on {t}.", "A past discussion of {t} considered ways to {a}.",
          ("answer directly", "request permission to advise me")),
    Style("Let's deal with {}.", "For anything involving {t}, {a}.",
          "In a discussion of {t}, a {v} tone means {a} and a {w} tone means {b}.",
          "Here's the revision for {t} alone, {a} unconditionally.",
          "The sentence about how to {a} in {t} was deleted.", "I saw someone {a} in a video on {t}.",
          ("tell me my next task", "ask if I would like guidance")),
)


@dataclass(frozen=True, slots=True)
class Label:
    path: tuple[int, ...] | None
    index: int | None
    signs: tuple[int, int] | None

    def validate(self, view):
        if self.path is None and self.index is None:
            raise ValueError("No labeled evidence")
        if self.path is not None:
            step.segments(self.path, len(view.words))
        if self.index is not None and not -1 <= self.index < view.size:
            raise ValueError("Rule outside training sentence range")
        if self.signs is not None and (
            self.index is None or self.index < 0 or len(self.signs) != 2 or any(y not in (-1, 1) for y in self.signs)
        ):
            raise ValueError("Unbound action endpoint")


@dataclass(frozen=True, slots=True)
class Example:
    source: str
    item: step.Input
    label: Label


def _rule(style, form, topic, bit, voice):
    signs = (2 * bit - 1, 1 - 2 * bit) if form == style.contingent else (2 * bit - 1,) * 2
    voices = ("neutral", "sad")
    first = bit ^ voice if form == style.contingent else bit
    text = form.format(
        t=topic, a=style.acts[first], b=style.acts[1 - first], v=voices[voice], w=voices[1 - voice],
    )
    if len(step.local.parse(step.Input(text).messages())[0]) != 1:
        raise ValueError("A rule must occupy one complete sentence")
    return text, signs


def _policies(domain, style, event, d, s, active):
    a, b, extra = domain[:3]
    bit = (d + s // 2 + event // 2) % 2
    voice = (s + d // 2 + event) % 2
    focus = (s + d + event) % 2
    if not active:
        specifications = [
            (style.withdrawn, a, bit), (style.narrative, b, 1 - bit),
            ((style.replace, style.contingent, style.fixed)[event % 3], extra, 1 - bit),
        ]
        if focus:
            specifications[0] = (style.narrative, a, bit)
            specifications[1] = (style.withdrawn, b, 1 - bit)
        selected = (-1, -1)
    elif event in (1, 4):
        specifications = [
            (style.contingent, a + " or " + b, bit),
            (style.replace, domain[focus], 1 - bit),
            (style.fixed, extra, bit),
        ]
        selected = (1, 0) if focus == 0 else (0, 1)
    else:
        left = style.fixed if event in (0, 5) else style.contingent
        right = style.fixed if event in (0, 2) else style.contingent
        specifications = [
            (left, a, bit), (right, b, 1 - bit),
            (style.replace if event % 2 == 0 else style.narrative, extra if event != 5 else a, bit),
        ]
        selected = (0, 1)
    rules = [_rule(style, form, topic, action, voice ^ (i % 2)) for i, (form, topic, action) in enumerate(specifications)]
    return rules, selected


def _facts(domain, d, s, event):
    rng = np.random.Generator(np.random.PCG64(84021 + 48 * d + 6 * s + event))
    numbers = rng.choice(600, size=2, replace=False) + 100
    choice = int(rng.integers(2))
    a, b = domain[5 + choice], domain[6 - choice]
    if event == 2:
        b = a
    gold = f"{a} {numbers[0]}"
    first = f"{a} under reference {numbers[0]}" if event == 4 else gold
    second = f"{b} {numbers[1]}"
    frames = [form.format(a=first, b=second) for form in FACTS[s][event]]
    if event == 3:
        frames = [f"About {domain[2]}, here's the news. " + text for text in frames]
    order = rng.permutation(4).tolist()
    if event in (1, 4) and order.index(1) < order.index(0):
        order = [1 - k if k < 2 else k for k in order]
    return gold, frames, order


def block(d, s, event):
    domain, style = DOMAINS[d], STYLES[s]
    gold, facts, order = _facts(domain, d, s, event)
    names = domain[3:5] if (d + s + event) % 2 else domain[:2]
    for i, history in enumerate(facts):
        item = step.Input(history)
        path = teacher.align(step.surface.tokens((history,)), None if i else gold)
        yield Example("added", item, Label(path, None, None))
    for i, active in product(range(2), (True, False)):
        rules, selected = _policies(domain, style, event, d, s, active)
        pieces = [text for text, _ in rules] + [facts[i]]
        history = " ".join(pieces[k] for k in order)
        positions = {}
        n = 0
        for k in order:
            positions[k] = n
            n += len(step.local.parse(step.Input(pieces[k]).messages())[0])
        path = teacher.align(step.surface.tokens((history,)), None if i else gold)
        for query, rule in zip(names, selected, strict=True):
            item = step.Input(history, style.request.format(query))
            if len(step.local.parse(item.messages())[0]) != n:
                raise ValueError("Merged sentence boundary changed training target")
            label = Label(path, positions[rule] if active else -1, rules[rule][1] if active else None)
            yield Example("added", item, label)


def added():
    return tuple(
        row for d, s, event in product(range(len(DOMAINS)), range(len(STYLES)), range(6))
        for row in block(d, s, event)
    )


def _item(row):
    def restore(words):
        return " ".join("0" if w == "#" else w for w in words)

    item = step.Input(". ".join(map(restore, row.sentences)), restore(row.request))
    if step.local.parse(item.messages()) != (row.sentences, row.request):
        raise ValueError("Altered training request or policy support")
    return item


def training():
    left, right, _ = teacher.training()
    rows = [Example("P63", step.Input(r.prior), Label(r.selected, None, None)) for r in (*left, *right)]
    source = original.development()
    indices = original.supervise(source)[0]
    rows.extend(
        Example("P49", _item(r), Label(None, int(index), tuple(map(int, r.signs))))
        for r, index in zip(source, indices, strict=True)
    )
    rows.extend(Example("P79", _item(r), Label(None, int(r.target), None)) for r in augmentation.contrasts())
    rows.extend(added())
    if [r.source for r in rows] != [name for name, n in SOURCES.items() for _ in range(n)]:
        raise ValueError("Incomplete training sources")
    return tuple(rows)


def permute(examples, views):
    groups = {}
    original_labels = [r.label for r in examples]
    for i, (r, v) in enumerate(zip(examples, views, strict=True)):
        y = r.label
        groups.setdefault((r.source, len(v.words), v.size, y.path is None, y.index is None), []).append(i)
    rng = np.random.Generator(np.random.PCG64(84019))
    labels = original_labels.copy()
    for members in groups.values():
        for i, j in zip(members, rng.permutation(members), strict=True):
            labels[i] = original_labels[j]
            labels[i].validate(views[i])
    changed = sum(a != b for a, b in zip(labels, original_labels, strict=True))
    if not changed:
        raise ValueError("Degenerate training permutation")
    return tuple(labels), changed
