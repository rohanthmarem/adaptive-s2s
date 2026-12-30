from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np

from scripts import v6_reasoning_acts_text as _official


__all__ = ("public_prompts", "prompt_hashes")

_PLAN = Path(__file__).resolve().parents[1] / "experiments/encoder_v6/natural_act_panel_plan.json"
_PLAN_SHA = "4108436ed8ae0e64b0f16f35e6a1dea80ac00550797360b1108a337432c45163"
_TEXT_SHA = "16cac618fd46d52e4a8776a71aa45ab7fff325e8ce51af928c2cc40b8e860983"
_FRAMES = (
    (
        "I've got two lines from our phrasebook to run by you. {facts} "
        "A line is ready for the printer once its review is finished and the editor has signed off. "
        "Both are required. If I read a line as an exclamation, please offer to check it. "
        "If I make a statement, just acknowledge it. {request}",
        "If I ask a question, could you let me know whether that line is ready for the printer?",
        "If I ask a question, could you let me know whether that line isn't ready for the printer?",
        "Actually, whatever tone I use for the next line, please just acknowledge it.",
    ),
    (
        "I'm working on a couple of phrasebook entries. {request} "
        "For a statement, an acknowledgment will do. For an exclamation, I'd appreciate an offer to check the entry. "
        "To go to press, an entry needs a finished review and the editor's go-ahead. "
        "Once it has both, it's ready. {facts}",
        "When an entry sounds like a question, I'd like to know whether it's ready to go to press.",
        "When an entry sounds like a question, I'd like to know whether it's not ready to go to press.",
        "One change for my next entry only. Please just acknowledge it, even if it's a question or an exclamation.",
    ),
)


def _together(entries):
    notes = []
    for line, approved, reviewed in entries:
        review = "is finished" if reviewed else "isn't finished yet"
        signoff = "has" if approved else "hasn't"
        notes.append(f'The review of "{line}" {review}, and the editor {signoff} signed off on it.')
    return " ".join(notes)


def _apart(entries):
    reviews = ("We haven't finished reviewing", "We've finished reviewing")
    approvals = ("doesn't have", "has")
    return " ".join(
        [f'{reviews[reviewed]} "{line}".' for line, _, reviewed in entries]
        + [f'"{line}" {approvals[approved]} the editor\'s go-ahead.' for line, approved, _ in entries]
    )


_LAYOUTS = (_together, _apart)


def _messages(history, line):
    contents = (_official.SYSTEM, history, "Understood.", line)
    return tuple(zip(_official.ROLES, contents, strict=True))


def public_prompts():
    if _official.sha(_PLAN) != _PLAN_SHA or _official.sha(_official.__file__) != _TEXT_SHA:
        raise ValueError("Changed P74 plan or official gloss source")
    prompts = []
    for pair, frame, layout in product(_official.PAIRS[3:], _FRAMES, _LAYOUTS):
        body, first, second, update = frame
        for left, right in (pair, pair[::-1]):
            for a, b, c, d in product((False, True), repeat=4):
                facts = layout(((left, a, b), (right, c, d)))
                for request, suffix in ((first, ""), (second, ""), (first, " " + update)):
                    history = body.format(facts=facts, request=request) + suffix
                    prompts.extend(_messages(history, line) for line in pair)
    if len(prompts) != 1536 or len(set(map(_official.identity, prompts))) != len(prompts):
        raise ValueError("Missing or duplicate P74 prompt")
    return tuple(sorted(prompts, key=_official.identity))


def prompt_hashes():
    return np.frombuffer(b"".join(map(_official.identity, public_prompts())), np.uint8).reshape(1536, 32)
