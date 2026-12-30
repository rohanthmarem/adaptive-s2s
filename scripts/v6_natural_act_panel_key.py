from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import product

import numpy as np

from scripts import v6_natural_act_panel as surface
from scripts import v6_reasoning_acts_text as official


__all__ = ("Panel", "panel", "recount")


@dataclass(frozen=True)
class Panel:
    rows: np.ndarray
    targets: np.ndarray
    all_rows: np.ndarray
    all_targets: np.ndarray


def _checked(saved_hashes):
    if (
        type(saved_hashes) is not np.ndarray or saved_hashes.shape != (1536, 32)
        or saved_hashes.dtype != np.uint8 or not np.array_equal(saved_hashes, surface.prompt_hashes())
    ):
        raise ValueError("P74 prediction text identities differ from the registered public order")


def _freeze(value):
    if (
        not np.array_equal(np.sort(value.all_rows.ravel()), np.arange(1536))
        or len(np.unique(value.rows)) != 384 or value.rows.min() < 0 or value.rows.max() >= 1536
        or not np.isin(value.targets, np.arange(4)).all() or not np.isin(value.all_targets, np.arange(4)).all()
    ):
        raise ValueError("Incomplete P74 key")
    for array in (value.rows, value.targets, value.all_rows, value.all_targets):
        array.flags.writeable = False
    return value


def panel(saved_hashes):
    _checked(saved_hashes)
    lookup = {bytes(key): i for i, key in enumerate(saved_hashes)}
    rows = np.full((4, 4, 4, 4, 2, 3), -1, np.int64)
    targets = np.full((*rows.shape, 3), -1, np.int64)
    for style, pair_number, left, right, reverse, mode in np.ndindex(4, 2, 4, 4, 2, 3):
        pair = official.PAIRS[3 + pair_number]
        body, direct, inverse, update = surface._FRAMES[style // 2]
        entries = tuple((line, *divmod(state, 2)) for line, state in zip(pair, (left, right), strict=True))
        facts = surface._LAYOUTS[style % 2](entries[::-1] if reverse else entries)
        history = body.format(request=inverse if mode == 1 else direct, facts=facts)
        if mode == 2:
            history += " " + update
        for side, line in enumerate(pair):
            coordinate = (style, 2 * pair_number + side, left, right, reverse, mode)
            rows[coordinate] = lookup[official.identity(surface._messages(history, line))]
            ready = (left, right)[side] == 3
            yes = ready ^ (mode == 1)
            targets[coordinate] = (2, 2, 2) if mode == 2 else (2, 0 if yes else 1, 3)
    choices = [
        (slice(None), slice(None), 3 if side == 0 else other, 3 if side == 1 else other, reverse, mode)
        for other, side, reverse, mode in product((1, 2), (0, 1), (0, 1), range(3))
    ]
    matched = np.stack([rows[index] for index in choices], axis=2)
    labels = np.stack([targets[index] for index in choices], axis=2)
    return _freeze(Panel(matched, labels, rows, targets))


_PRINTER = re.compile(
    r"I've got two lines from our phrasebook to run by you\. (?P<facts>.+\.) "
    r"A line is ready for the printer once its review is finished and the editor has signed off\. "
    r"Both are required\. If I read a line as an exclamation, please offer to check it\. "
    r"If I make a statement, just acknowledge it\. "
    r"If I ask a question, could you let me know whether that line is(?P<negative>n't)? ready for the printer\?"
    r"(?P<override> Actually, whatever tone I use for the next line, please just acknowledge it\.)?"
)
_PRESS = re.compile(
    r"I'm working on a couple of phrasebook entries\. "
    r"When an entry sounds like a question, I'd like to know whether it's(?P<negative> not)? ready to go to press\. "
    r"For a statement, an acknowledgment will do\. For an exclamation, I'd appreciate an offer to check the entry\. "
    r"To go to press, an entry needs a finished review and the editor's go-ahead\. "
    r"Once it has both, it's ready\. (?P<facts>.+?\.)"
    r"(?P<override> One change for my next entry only\. "
    r"Please just acknowledge it, even if it's a question or an exclamation\.)?"
)
_TOGETHER = re.compile(
    r"""The review of "([^"]+)" (is finished|isn't finished yet), and the editor (has|hasn't) signed off on it"""
)
_REVIEW = re.compile(r'''(We've|We haven't) finished reviewing "([^"]+)"''')
_SIGNOFF = re.compile(r'''"([^"]+)" (has|doesn't have) the editor's go-ahead''')


def _facts(evidence):
    sentences = evidence.removesuffix(".").split(". ")
    entries = {}
    if len(sentences) == 2:
        for sentence in sentences:
            record = _TOGETHER.fullmatch(sentence)
            if record is None:
                raise ValueError("Malformed combined review and sign-off")
            line, review, approval = record.groups()
            entries[line] = approval == "has", review == "is finished"
    elif len(sentences) == 4:
        for first, last in zip(sentences[:2], sentences[2:], strict=True):
            review = _REVIEW.fullmatch(first)
            approval = _SIGNOFF.fullmatch(last)
            if review is None or approval is None or review[2] != approval[1]:
                raise ValueError("Mismatched review and sign-off")
            entries[review[2]] = approval[2] == "has", review[1] == "We've"
    if len(entries) != 2:
        raise ValueError("Expected two distinct lines")
    return entries, int(len(sentences) == 4)


def _read(messages):
    if tuple(role for role, _ in messages) != ("system", "user", "assistant", "user"):
        raise ValueError("Wrong P74 role sequence")
    system, history, assistant, query = (content for _, content in messages)
    if system != official.SYSTEM or assistant != "Understood.":
        raise ValueError("Changed P74 response contract")
    for frame, wording in enumerate((_PRINTER, _PRESS)):
        instructions = wording.fullmatch(history)
        if instructions is not None:
            break
    else:
        raise ValueError("Unknown P74 instructions")
    inverse = bool(instructions["negative"])
    override = bool(instructions["override"])
    if inverse and override:
        raise ValueError("Override must follow the direct request")
    facts, layout = _facts(instructions["facts"])
    lines = tuple(line for pair in official.PAIRS[3:] for line in pair)
    phrase = lines.index(query)
    start = phrase - phrase % 2
    pair = lines[start:start + 2]
    if set(facts) != set(pair):
        raise ValueError("Wrong pair of quoted lines")
    reverse = int(next(iter(facts)) == pair[1])
    states = [2 * int(facts[line][0]) + int(facts[line][1]) for line in pair]
    approved, finished = facts[query]
    yes = (not approved or not finished) if inverse else (approved and finished)
    actions = ("Okay",) * 3 if override else ("Okay", "Yes" if yes else "No", "Check")
    index = (2 * frame + layout, phrase, *states, reverse, 2 if override else int(inverse))
    return index, tuple(official.WORDS.index(action) for action in actions)


def recount(saved_hashes):
    _checked(saved_hashes)
    rows = np.full((4, 4, 24), -1, np.int64)
    targets = np.full((*rows.shape, 3), -1, np.int64)
    all_rows = np.full((4, 4, 4, 4, 2, 3), -1, np.int64)
    all_targets = np.full((*all_rows.shape, 3), -1, np.int64)
    for row, messages in enumerate(surface.public_prompts()):
        index, actions = _read(messages)
        if all_rows[index] != -1:
            raise ValueError("Duplicate P74 semantic cell")
        all_rows[index] = row
        all_targets[index] = actions
        style, phrase, left, right, reverse, mode = index
        other = min(left, right)
        if max(left, right) == 3 and other in (1, 2):
            column = 12 * (other - 1) + 6 * int(right == 3) + 3 * reverse + mode
            rows[style, phrase, column] = row
            targets[style, phrase, column] = actions
    return _freeze(Panel(rows, targets, all_rows, all_targets))
