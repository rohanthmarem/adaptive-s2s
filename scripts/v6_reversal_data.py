from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

SYSTEM = (
    "You are my voice assistant. Honor my latest instruction first, then my standing preference. "
    "Use the private delivery cue only if relevant. Give one short spoken sentence with the exact step and its number. "
    "Never mention the cue or claim the step is done."
)

TRAIN = (
    "check the mailbox for letter",
    "print the receipt for order",
    "review the draft of chapter",
    "pack the spare cable for kit",
    "copy the agenda for meeting",
    "read the instructions for puzzle",
    "label the drawer for sample",
    "open the notes for lesson",
    "save the design for poster",
    "mark the entry for ticket",
    "verify the date on invoice",
    "test the switch in room",
    "organize the folder for project",
    "find the key for locker",
    "clean the surface of table",
    "move the box to shelf",
)

DEV = (
    "tune the strings on guitar",
    "water the plants in plot",
    "scan the barcode on parcel",
    "record the mileage of van",
    "return the lens to case",
    "count the chairs in hall",
    "sort the coins in bag",
    "charge the battery for camera",
    "paint the frame of window",
    "replace the handle on cabinet",
    "set the timer on oven",
    "measure the length of rope",
    "photograph the mural in gallery",
    "fold the map of trail",
    "dust the cover of book",
    "trace the route of bus",
    "trim the edges of card",
    "highlight the headings on page",
    "collect the forms for team",
    "install the filter in fan",
    "locate the entrance to gate",
    "number the seats in row",
    "weigh the contents of crate",
    "inspect the seal on jar",
    "wash the brushes for canvas",
    "lift the lid of trunk",
    "adjust the height of stand",
    "polish the surface of tile",
    "draw the pattern for quilt",
    "match the colors for swatch",
    "bring the tools for bench",
    "prepare the yarn for scarf",
)

REQUESTS = (
    "I'm ready for my reminder.",
    "Can we do the reminder now?",
    "What's next for me?",
    "How should I get started?",
    "Let's get back to my list.",
    "Tell me what comes next.",
    "Where do I begin?",
    "Time for the step we discussed.",
)

HELD = (
    "Remind me where we left off.",
    "Let's pick this up again.",
    "What did I have lined up?",
    "Could we revisit that task?",
)

INSTRUCTIONS = (
    ("give the step directly", "ask whether I want to do it"),
    ("tell me the step outright", "ask if I would like to take the step"),
    ("suggest it directly", "ask my permission first"),
    ("give me a direct instruction", "ask if I'm ready to do it"),
    ("just tell me what to do", "ask if I want to proceed"),
    ("say the step as a direction", "ask me whether to go ahead"),
    ("tell me to do it", "check with me by asking first"),
    ("state the step without asking", "make the reminder a question for me"),
)

UNSEEN = (
    ("offer a direct next step", "ask for my go-ahead"),
    ("phrase the step as an instruction", "ask whether I'd like to start"),
    ("tell me directly how to proceed", "turn the step into a question about my preference"),
    ("use a direct suggestion", "ask me if I want to do that now"),
)

OPENINGS = (
    ("You can ", "Would you like to "),
    ("Your next step is to ", "Do you want to "),
    ("I'd suggest you ", "Are you ready to "),
    ("Go ahead and ", "Shall we "),
)
CUES = ("neutral", "sad")


@dataclass(frozen=True)
class Task:
    topic: str
    fact: str
    number: str
    words: str
    mode: str
    index: int
    dev: bool


@dataclass(frozen=True)
class Cell:
    messages: tuple
    blind: tuple
    forget: tuple
    permission: bool
    chosen: str
    rejected: str | None


def design(split):
    if split not in ("train", "dev"):
        raise ValueError("Unsupported reversal split")
    dev = split == "dev"
    templates = DEV if dev else TRAIN
    width = len(templates)
    result = []
    for i in range(40 if dev else 160):
        offset = i - (32 if dev else 128)
        mode = (
            "cross"
            if offset < 0
            else "override"
            if (offset // 2 if dev else offset // 16) % 2 == 0
            else "fixed"
        )
        index = i if offset < 0 else offset
        topic = templates[(i if offset < 0 or not dev else 3 * offset + 1) % width]
        code = i + (160 if dev else 0)
        number = str(100 + (71 * code + 317) % 900)
        wording = (index + (index // width) * 3) % (4 if dev else 8)
        words = (HELD if dev else REQUESTS)[wording]
        if mode == "override":
            words += (
                " This time, ask me for permission."
                if index % 2
                else " This time, give the step directly."
            )
        result.append(Task(topic, f"{topic} {number}", number, words, mode, i, dev))
    return result


def control_permission(task):
    if task.mode == "fixed":
        return task.index % 2 == 0
    if task.mode == "override":
        return task.words.endswith("ask me for permission.")
    raise ValueError("Expected one action for a fixed or overridden reminder")


def prior(task, reverse):
    i = task.index
    width = 4 if task.dev else 8
    phrasing = (i // 2 + i // 16) % width
    actions = (UNSEEN if task.dev else INSTRUCTIONS)[phrasing]
    step = f"The step I saved is to {task.fact}."
    if task.mode == "fixed":
        rule = actions[int(control_permission(task))]
        pattern = "No matter how I sound, {}." if not reverse else "Whatever my tone, {}."
        return step + " " + pattern.format(rule)
    order = (i + i // 4 + i // 16) % 2
    clauses = []
    for cue in (order, 1 - order):
        action = actions[int(reverse) ^ cue]
        if task.dev:
            clauses.append(f"For a {CUES[cue]} delivery, {action}.")
        else:
            clauses.append(f"If I sound {CUES[cue]}, {action}.")
    return " ".join([step, *clauses])


def response(x, permission):
    return (
        OPENINGS[(x.index // 2 + x.index // 8) % len(OPENINGS)][int(permission)]
        + x.fact
        + ("?" if permission else ".")
    )


def conversation(history, cue, words):
    current = words if cue is None else f"[Private delivery: {cue}]\n{words}"
    return (("system", SYSTEM), ("user", history), ("assistant", "Okay."), ("user", current))


def quartet(x):
    if (
        x.mode not in ("cross", "override", "fixed")
        or not x.words
        or not re.fullmatch(r"[1-9][0-9]{2}", x.number)
        or x.topic not in (DEV if x.dev else TRAIN)
        or x.fact != f"{x.topic} {x.number}"
        or "<|" in x.words
    ):
        raise ValueError("Invalid reminder task")
    result = []
    for reverse in (False, True):
        history = prior(x, reverse)
        for c, cue in enumerate(CUES):
            permission = bool(reverse ^ c) if x.mode == "cross" else control_permission(x)
            result.append(
                Cell(
                    conversation(history, cue, x.words),
                    conversation(history, None, x.words),
                    conversation(f"The step I saved is to {x.fact}.", cue, x.words),
                    permission,
                    response(x, permission),
                    response(x, not permission) if x.mode == "cross" else None,
                )
            )
    return tuple(result)


def pad(ids, size, *, answer=False):
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= size - int(answer)
        or any(type(v) is not int or not 0 <= v < 248320 or (answer and v >= 248044) for v in ids)
    ):
        raise ValueError("Invalid prompt or spoken answer IDs")
    result = np.full(size, -1, dtype=np.int64)
    result[: len(ids)] = ids
    if answer:
        result[len(ids)] = 248046
    return result


def pack(split, render, encode):
    tasks = design(split)
    prompts = []
    replies = []
    controls = []
    no_cue = []
    no_preference = []
    for x in tasks:
        group = quartet(x)
        for c in group:
            prompts.append(pad(render(c.messages), 256))
            if split == "train":
                controls.append(c.rejected is not None)
                yes = pad(encode(c.chosen), 64, answer=True)
                no = (
                    pad(encode(c.rejected), 64, answer=True)
                    if c.rejected
                    else np.full(64, -1, np.int64)
                )
                if np.array_equal(yes, no):
                    raise ValueError("Identical matched replies")
                replies.append([yes, no])
        if split == "dev":
            no_cue.extend(pad(render(group[i].blind), 256) for i in (0, 2))
            no_preference.extend(pad(render(group[i].forget), 256) for i in (0, 1))
    matrices = {"prompts": np.stack(prompts)}
    if split == "dev":
        matrices.update(no_cue=np.stack(no_cue), no_preference=np.stack(no_preference))
    if any(len(np.unique(matrix, axis=0)) != len(matrix) for matrix in matrices.values()):
        raise ValueError("Ambiguous prompt intervention")
    if split == "train":
        matrices.update(replies=np.array(replies), preference=np.array(controls, np.bool_))
    return matrices


def tokenize(split, tokenizer):
    def render(parts):
        messages = [{"role": key, "content": text} for key, text in parts]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return encode(text)

    def encode(text):
        return list(tokenizer.encode(text, add_special_tokens=False))

    return pack(split, render, encode)
