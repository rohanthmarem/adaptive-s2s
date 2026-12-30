from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import product

import numpy as np

from scripts import v6_act_transfer_panel as surface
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
        type(saved_hashes) is not np.ndarray or saved_hashes.dtype != np.uint8 or saved_hashes.shape != (1536, 32)
        or not np.array_equal(saved_hashes, surface.prompt_hashes())
    ):
        raise ValueError("P62 prediction text identities differ from the registered public order")


def _freeze(value):
    if (
        not np.array_equal(np.sort(value.all_rows.ravel()), np.arange(1536))
        or len(np.unique(value.rows)) != 384 or value.rows.min() < 0 or value.rows.max() >= 1536
        or not np.isin(value.targets, np.arange(4)).all() or not np.isin(value.all_targets, np.arange(4)).all()
    ):
        raise ValueError("Incomplete language key")
    for array in (value.rows, value.targets, value.all_rows, value.all_targets):
        array.flags.writeable = False
    return value


def panel(saved_hashes):
    _checked(saved_hashes)
    where = {bytes(key): i for i, key in enumerate(saved_hashes)}
    rows = np.full((4, 4, 4, 4, 2, 3), -1, np.int64)
    truth = np.full((*rows.shape, 3), -1, np.int64)
    dimensions = (4, 2, 4, 4, 2, 3)
    for style, pair_index, left, right, reverse, mode in np.ndindex(dimensions):
        pair = official.PAIRS[pair_index + 3]
        intro, direct, inverse, change = surface._FRAMES[style // 2]
        entries = tuple(
            (line, surface._EDITOR[state // 2], surface._REVIEW[state % 2])
            for line, state in zip(pair, (left, right), strict=True)
        )
        evidence = surface._LAYOUTS[style % 2](entries[::-1] if reverse else entries)
        parts = [intro, inverse if mode == 1 else direct, evidence]
        if mode == 2:
            parts.append(change)
        for side, line in enumerate(pair):
            index = (style, 2 * pair_index + side, left, right, reverse, mode)
            messages = surface._messages(" ".join(parts), line)
            rows[index] = where[official.identity(messages)]
            cleared = (left, right)[side] == 3
            answer = int(not cleared) if mode == 0 else int(cleared)
            truth[index] = (2, 2, 2) if mode == 2 else (2, answer, 3)
    selected = [
        (3 if ready == 0 else missing, 3 if ready == 1 else missing, reverse, mode)
        for missing, ready, reverse, mode in product((1, 2), (0, 1), (0, 1), range(3))
    ]
    matched = np.stack([rows[(slice(None), slice(None), *ix)] for ix in selected], axis=2)
    labels = np.stack([truth[(slice(None), slice(None), *ix)] for ix in selected], axis=2)
    return _freeze(Panel(matched, labels, rows, truth))


_EDITOR = r'The editor has (approved|yet to approve) "([A-Za-z ]+)"'
_REVIEW = r"is (complete|still pending)"
_COMBINED = re.compile(_EDITOR + r", and its review " + _REVIEW)
_SEPARATE = re.compile(r'The review of "([A-Za-z ]+)" ' + _REVIEW)


def _facts(sentences):
    entries = {}
    if len(sentences) == 2:
        for sentence in sentences:
            record = _COMBINED.fullmatch(sentence)
            if record is None:
                raise ValueError("Unclear combined evidence")
            approval, line, review = record.groups()
            entries[line] = approval == "approved", review == "complete"
    elif len(sentences) == 4:
        for first, last in zip(sentences[:2], sentences[2:], strict=True):
            approval = re.fullmatch(_EDITOR, first)
            review = _SEPARATE.fullmatch(last)
            if approval is None or review is None or approval[2] != review[1]:
                raise ValueError("Misaligned separate evidence")
            entries[approval[2]] = approval[1] == "approved", review[2] == "complete"
    if len(entries) != 2:
        raise ValueError("Expected two distinct entries")
    return entries


def _instructions(sentences):
    if len(sentences) != 6:
        raise ValueError("Unexpected instruction count")
    intro, gate, complement, first, second, question = sentences
    if intro == "I'm rehearsing lines for a phrasebook":
        frame = 0
        expected = (
            "A line is cleared for print once the editor has approved it and its review is complete",
            "It's on hold if either step is still pending",
            "If I read a line as a statement, just acknowledge it",
            "If I exclaim it, offer to check it",
        )
        requests = ("When I read one as a question, tell me whether it's cleared for print",
                    "When I read one as a question, tell me whether it's on hold")
        change = ("One change for the next line only",
                  "Just acknowledge it, even if I ask a question or make an exclamation")
    elif intro == "Help me sort out the next edition":
        frame = 1
        expected = (
            "We can publish an entry as soon as we have both the editor's approval and a finished review",
            "Until we have both, the entry has to wait",
            "If you hear an exclamation, offer to check the entry",
            "A plain statement needs only an acknowledgment",
        )
        requests = ("Treat a questioning tone as me asking whether we can publish that entry now",
                    "Treat a questioning tone as me asking whether that entry still has to wait")
        change = ("Actually, set that routine aside for the next entry",
                  "Whatever tone I use, just acknowledge it")
    else:
        raise ValueError("Unknown user frame")
    if (gate, complement, first, second) != expected or question not in requests:
        raise ValueError("Ambiguous user instructions")
    return frame, question == requests[1], change


def _read(messages):
    if tuple(role for role, _ in messages) != ("system", "user", "assistant", "user"):
        raise ValueError("Wrong role sequence")
    system, history, acknowledgment, query = (content for _, content in messages)
    if system != official.SYSTEM or acknowledgment != "Understood." or not history.endswith("."):
        raise ValueError("Changed response contract")
    parts = history[:-1].split(". ")
    frame, inverse, change = _instructions(parts[:6])
    override = tuple(parts[-2:]) == change
    if override and inverse:
        raise ValueError("Override must supersede the direct request")
    evidence = parts[6:-2] if override else parts[6:]
    facts = _facts(evidence)
    lines = [line for pair in official.PAIRS[3:] for line in pair]
    phrase = lines.index(query)
    pair = lines[phrase - phrase % 2:phrase - phrase % 2 + 2]
    if set(facts) != set(pair):
        raise ValueError("Incorrect official phrase pair")
    reverse = int(next(iter(facts)) == pair[1])
    states = [2 * int(facts[line][0]) + int(facts[line][1]) for line in pair]
    approved, finished = facts[query]
    yes = (not approved or not finished) if inverse else (approved and finished)
    actions = ("Okay",) * 3 if override else ("Okay", "Yes" if yes else "No", "Check")
    index = (2 * frame + int(len(evidence) == 4), phrase, *states, reverse, 2 if override else int(inverse))
    return index, tuple(official.WORDS.index(word) for word in actions)


def recount(saved_hashes):
    _checked(saved_hashes)
    rows = np.full((4, 4, 24), -1, np.int64)
    labels = np.full((4, 4, 24, 3), -1, np.int64)
    all_rows = np.full((4, 4, 4, 4, 2, 3), -1, np.int64)
    all_labels = np.full((4, 4, 4, 4, 2, 3, 3), -1, np.int64)
    for i, messages in enumerate(surface.public_prompts()):
        index, actions = _read(messages)
        if all_rows[index] != -1:
            raise ValueError("Repeated semantic cell")
        all_rows[index] = i
        all_labels[index] = actions
        style, phrase, left, right, reverse, mode = index
        missing = min(left, right)
        if max(left, right) == 3 and missing in (1, 2):
            history = 12 * (missing - 1) + 6 * int(right == 3) + 3 * reverse + mode
            rows[style, phrase, history] = i
            labels[style, phrase, history] = actions
    return _freeze(Panel(rows, labels, all_rows, all_labels))
