from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .policy import ReplyPlan, ReplyTurn
from .policy_grounding_live import engine_lookup

if TYPE_CHECKING:
    from .llm import Turn


_TRANSFORM = re.compile(
    r"\b(?:echo|repeat|mirror|translate|rephrase|transcribe|paraphrase|restate|rewrite|correct|"
    r"summarize|summarise|spell|read back) (?:back )?(?:to me )?(?:all|each|every|everything|"
    r"anything|whatever|my|what i|what we|the next|this next)\b"
    r"|\b(?:replies|responses|answers|messages|output) (?:only|in|as|using|must|should|to be)\b"
    r"|\b(?:each|next|every|future|short|brief|single|one-word) (?:reply|answer|response)s?\b"
    r"|\b(?:don'?t|do not|never|avoid) (?:give|provide|tell|answer|respond|reply)\b"
)
_LANGUAGE = re.compile(
    r"\b(?:i|we) (?:can |could )?(?:only |just |don'?t |do not |can'?t |cannot )"
    r"(?:understand|read|speak|write|communicate)\b"
    r"|\b(?:speak|reply|respond|write|answer|communicate|talk) (?:to me |with me )?(?:only |just )?(?:in|using)\b"
    r"|(?:\b(?:practi[cs]e|practi[cs]ing|learning|speak|chat in|converse in|switch to|stick to|"
    r"stick with|continue in)|\b(?:please|kindly|can you|could you|let's|can we|you to|should) use|^use) "
    r"(?!(?:my|the|our|their|your|it|this|that|an?|to|with|about|on|for|at|from|as)\b)"
    r"(?:only |just )?[a-z]+(?: [a-z]+)?(?:$| (?:for|during|when|please|only|instead|while|with|until|as|in)\b)"
)
_FORMAT = re.compile(
    r"\b(?:translat(?:ed|ion)|rephrased|formatted|encoded|expressed|rendered|spelled|written|converted|"
    r"format|notation|uppercase|lowercase|caps|capital letters|digits|verbatim|"
    r"json|yaml|xml|csv|html|markdown|binary|hexadecimal|ascii|unicode)\b"
    r"|\b(?:as|using|into|in) (?:an? )?(?:single |plain |short |full |simple |complete )?"
    r"(?:words?|letters?|numbers?|numerals?|sentences?|phrases?|language|code|poem|haiku|table|list|"
    r"bullets?|bullet points?|rhyme|verse)\b"
)
_MEDIUM = re.compile(
    r"(?!(?:the|our|my|this|that|an?|terminal|zone|section|platform|room|gate|on|from|at|by|"
    r"early|late|local time)\b)[a-z]+(?: [a-z]+){0,2}"
)
_DESTINATION = re.compile(r"\b(?:arrive|arrives|arriving|land|lands|landing|stay|staying|located)$")


def scoped_lookup(
    text: str,
    prior_turns: Sequence[Turn],
    *,
    verified_prefix: tuple[tuple[str, str], ...] = (),
) -> ReplyPlan | None:
    plan = engine_lookup(text, prior_turns, verified_prefix=verified_prefix)
    if not plan:
        return None
    words = ReplyTurn.parse(text).words
    before, _, tail = words.rpartition(" in ")
    if _FORMAT.search(words) or (before and _MEDIUM.fullmatch(tail) and not _DESTINATION.search(before)):
        return None
    for turn in prior_turns:
        if turn.role == "user":
            previous = ReplyTurn.parse(turn.text).words
            if _LANGUAGE.search(previous) or _TRANSFORM.search(previous):
                return None
    return plan
