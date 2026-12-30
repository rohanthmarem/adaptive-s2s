from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np

from scripts import v6_reasoning_acts_text as _official


__all__ = ("public_prompts", "prompt_hashes")

_PLAN = Path(__file__).resolve().parents[1] / "experiments/encoder_v6/act_transfer_panel_plan.json"
_PLAN_SHA = "d6e77466a8f7768c6d639dcaf90af0f74013534b490a617ed42edc8bef0459dc"
_TEXT_SHA = "16cac618fd46d52e4a8776a71aa45ab7fff325e8ce51af928c2cc40b8e860983"
_FRAMES = (
    (
        "I'm rehearsing lines for a phrasebook. A line is cleared for print once the editor has approved it "
        "and its review is complete. It's on hold if either step is still pending. "
        "If I read a line as a statement, just acknowledge it. If I exclaim it, offer to check it.",
        "When I read one as a question, tell me whether it's cleared for print.",
        "When I read one as a question, tell me whether it's on hold.",
        "One change for the next line only. Just acknowledge it, even if I ask a question or make an exclamation.",
    ),
    (
        "Help me sort out the next edition. We can publish an entry as soon as we have both the editor's approval "
        "and a finished review. Until we have both, the entry has to wait. "
        "If you hear an exclamation, offer to check the entry. A plain statement needs only an acknowledgment.",
        "Treat a questioning tone as me asking whether we can publish that entry now.",
        "Treat a questioning tone as me asking whether that entry still has to wait.",
        "Actually, set that routine aside for the next entry. Whatever tone I use, just acknowledge it.",
    ),
)
_EDITOR = ('The editor has yet to approve "{}"', 'The editor has approved "{}"')
_REVIEW = ("is still pending", "is complete")


def _together(entries):
    return " ".join(f"{editor.format(line)}, and its review {review}." for line, editor, review in entries)


def _apart(entries):
    approvals = [editor.format(line) + "." for line, editor, _ in entries]
    reviews = [f'The review of "{line}" {review}.' for line, _, review in entries]
    return " ".join(approvals + reviews)


_LAYOUTS = (_together, _apart)


def _messages(history, line):
    return tuple(zip(_official.ROLES, (_official.SYSTEM, history, "Understood.", line), strict=True))


def public_prompts():
    if _official.sha(_PLAN) != _PLAN_SHA or _official.sha(_official.__file__) != _TEXT_SHA:
        raise ValueError("Changed P62 plan or official gloss source")
    prompts = []
    for pair, frame, layout in product(_official.PAIRS[3:], _FRAMES, _LAYOUTS):
        intro, first, second, change = frame
        for left, right in (pair, pair[::-1]):
            for a, b, c, d in product(_EDITOR, _REVIEW, _EDITOR, _REVIEW):
                evidence = layout(((left, a, b), (right, c, d)))
                for request, tail in ((first, ""), (second, ""), (first, " " + change)):
                    history = " ".join((intro, request, evidence)) + tail
                    prompts.extend(_messages(history, line) for line in pair)
    if len(prompts) != 1536 or len(set(map(_official.identity, prompts))) != len(prompts):
        raise ValueError("Missing or duplicate P62 prompt")
    return tuple(sorted(prompts, key=_official.identity))


def prompt_hashes():
    keys = b"".join(map(_official.identity, public_prompts()))
    return np.frombuffer(keys, np.uint8).reshape(1536, 32)
