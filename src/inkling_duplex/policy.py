from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from .policy_acoustics import (
    TONE_ACTION,
    V5_STRONG_HESITATION,
    FinalSpan,
    span_delivery,
)

POLICY_GUIDANCE = (
    " Follow the user's words first. Bracketed reply hints are private and optional. "
    "Never label feelings, invent personal details or claim actions you have not taken."
)

_HINTS = {
    "answer": "Answer directly. Say if a needed fact is missing.",
    "hold": "Respect the pause. Do not proceed.",
    "confirm": "Acknowledge the decision without second-guessing it.",
    "accept": "Acknowledge the choice without finalizing it.",
    "flexible": "Offer flexibility without another question.",
    "brief": "Lead with the answer. Be concise.",
    "tentative": "Leave room for uncertainty. Ask only if needed.",
    "mixed": "Give one clear next step. Leave room to adjust.",
    "warm": "Show warm interest if it fits.",
    "support": "Respond gently. Offer help without assuming a problem.",
    "validate": "Acknowledge any difficulty calmly. Avoid blame.",
    "curious": "Show interest in the unexpected detail.",
}

_ENOUGH = r"i(?:'m| am) (?:good|fine|all set)"
_THANKS = r"(?:thanks|thank you)(?: so much| very much| though)?"
_DECLINE = re.compile(
    rf"(?:(?:oh )?(?:no|nah) (?:{_THANKS}(?: {_ENOUGH})?|{_ENOUGH} {_THANKS})|{_ENOUGH} {_THANKS})"
)
_HOLD = re.compile(
    r"^(?:(?:no|actually|please|wait) )*(?:(?:hold off|hold on|wait|pause|stop|not yet)\b"
    r"(?! (?:what|why|how|where|who|when|which)\b)|"
    r"(?:don't|do not) (?!forget|worry|you\b)|leave (?:it|them|the|that|my|our)\b)"
)
_EXPLICIT = re.compile(
    r"^(?:yes |no |sure )?(?:please )?(?:definitely|go ahead|i confirm|i've decided|"
    r"keep|set|confirm|send|book|cancel|choose|pick|schedule|sign|put|use|start|go with)\b"
    r"|\b(?:definitely|for sure|no need to ask|don't ask|do not ask|as planned)$"
)
_REQUEST_PREFIX = re.compile(
    r"^(?:(?:can|could|would|will) you |(?:i need|i want|i'd like) you to |do you know )(?:please )?"
)
_LITERAL = re.compile(
    r"^(?:please )?(?:repeat|translate|say|write|spell|explain|give me|answer|reply|respond|"
    r"just (?:give|say|tell|answer)|don't forget|without (?:an )?explanation|"
    r"(?:don't|do not|stop) (?:asking questions|respond|answer|explain|say|repeat))\b"
)
_SELF_REPORT = re.compile(
    r"^(?:i'm|i am|i feel) (?:feeling )?(?:(?:not|very|really|so|pretty|quite) ){0,2}"
    r"(?:angry|furious|upset|frustrated|sad|anxious|worried|nervous|scared|disappointed|"
    r"thrilled|delighted|excited|happy|relieved|grateful)\b"
)
_LOOKUP = re.compile(
    r"^(?:(?:what|which) (?:time|gate|platform|slot|terminal|track) "
    r"(?:is|are|does|do|will|did|am) .*\b(?:i|we|my|our|train|flight|bus|event|meeting|appointment|tour|"
    r"reservation|shuttle|boarding|board|depart|arrive)\b"
    r"|(?:what|which) port (?:is|does) .+\b(?:listen|listening|running|bound|deployed)\b"
    r"|(?:what|which) (?:room|floor|building|seat|table|desk|counter|locker) "
    r"(?:is|are|will|am) .+ (?:in|on|at|assigned|reserved|booked)$"
    r"|what(?:'s| is) (?:the|my|our) (?:[\w-]+ ){0,3}(?:password|passcode|pin|access code|"
    r"confirmation number|tracking number|booking reference|balance|appointment time|reservation time)\b"
    r"|when (?:does|will|is) (?:our|my|(?:the|this) (?:[\w-]+ ){0,2}"
    r"(?:garage|appointment|meeting|store|shop|office|train|flight|shuttle|bus|delivery|parcel)) "
    r"(?:[\w-]+ ){0,4}(?:open|close|arrive|depart|start|finish|end)\b)"
)
_FACT = re.compile(
    r"^(?:what(?:'s| is| are| time| number| date| day| year| room| gate| port| do| does| comes)|"
    r"who(?:'s| is| was| will)|when|where|which|how (?:do|does|many|much|long|far|old|late|early)|"
    r"calculate|convert|tell me)\b"
)
_CHOICE = re.compile(
    r"\b(?:(?:should work|works?)(?: for (?:me|us))?|(?:is|sounds?|seems?|should be) "
    r"(?:fine|ok|okay|good|reasonable)(?: (?:for|to) (?:me|us))?)$"
    r"|^(?:(?:yeah|sure|yes) )?(?:i|we) (?:can|could) (?:do|handle|make|take|manage) (?:that|it)$"
    r"|^i'm (?:fine|good) with (?:it|that)$"
)
_QUALIFIED = re.compile(
    r"\b(?:definitely|certainly|absolutely|already|decided|confirmed|for sure|no|not|never|"
    r"if|unless|but|except|only|because|when|while|although|since|\w+n't)\b|^(?:it|this) works$"
)
_TIME = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|morning|afternoon|"
    r"evening|noon|midnight|tonight|today|tomorrow|am|pm|o'clock|\d+:\d+)\b"
)
_QUESTIONS = re.compile(r"^(?:can|could|would|will|should|do|does|is|are|may|how|why|what|which)\b")
_PROPOSAL = re.compile(
    r"\b(?:(?:can|could|would|will|should|shall) (?:we|you|i)|want to|would you like|are you up for|"
    r"how (?:about|does|long should)|(?:what|which) (?:time|day|option|spot)|who wants|"
    r"where do you want|does .+ work|we (?:can|could)|either)\b",
    re.IGNORECASE,
)
_STATUS = re.compile(r"^(?:(?:my|his|her|our|their|your|the|it|this) |that (?!sounds? ))")
_OFFER = re.compile(r"^(?:(?:yeah|sure|yes) )?(?:i|we) (?:can|could) \w+")


@dataclass(frozen=True)
class ReplyPlan:
    action: str
    rendered_text: str
    direct_reply: str = ""


def final_cue(text: str, cue_suffix: str) -> dict[str, str]:
    if not cue_suffix.startswith('"'):
        return {}
    try:
        quoted, end = json.JSONDecoder().raw_decode(cue_suffix)
    except ValueError:
        return {}
    if quoted != " ".join(text.split()):
        return {}
    suffix = cue_suffix[end:].rsplit(";", 1)[-1].strip()
    tags = {}
    for token in suffix.split():
        if re.fullmatch(r"w\d+(?:-w\d+)?", token):
            continue
        key, sep, value = token.partition("=")
        if not sep or not value or key in tags:
            return {}
        tags[key] = value
    return tags if tags.get("evidence") == "good" else {}


def _without_context(history: Sequence[str]) -> bool:
    if not history:
        return True
    if len(history) != 1:
        return False
    last = history[0].strip()
    return (
        last.endswith("?")
        and len(last.split()) <= 10
        and not re.search(r"[\d.!?;:\n]", last[:-1])
        and bool(
            re.match(
                r"^(?:anything|something|need|want|ready|quick question|how can i)\b", last, re.IGNORECASE
            )
        )
    )


def _no_source(clean: str, words: str, history: Sequence[str]) -> str:
    if (
        not _without_context(history)
        or re.search(r"""[.!?]\s|['"‘“]\w+['"’”]|\s['"‘“]|\d""", clean)
        or re.search(
            r"\b(?:if|or|according|from my|given|suppose|assuming|says|said|quoted|story|passage)\b", words
        )
    ):
        return ""
    if re.fullmatch(
        r"how (?:many hours|far) (?:ahead|behind) is [\w ]+ (?:right )?now", words
    ) and not re.search(r"\b(?:of|from|than|utc|gmt|compared)\b", words):
        return "I'd need a reference time zone to compare."
    if _LOOKUP.search(words):
        return "I don't have that detail here."
    return ""


def _check_choice(tags: dict[str, str], ranked: bool) -> bool:
    if ranked or "hesitation" in tags or "urgency" in tags:
        return tags.get("hesitation") == "high"
    evidence = (
        tags.get("appeal") == "high",
        tags.get("uncertain") == "likely",
        tags.get("filler") == "likely",
        tags.get("cutoff") == "likely",
    )
    trailing = tags.get("terminal") == "rise" or tags.get("length") == "long"
    return sum(evidence) + trailing >= 2


def _choice_question(words: str) -> str:
    if _TIME.search(words):
        return "Would a different time work better for you?"
    if re.search(r"\bi (?:can|could)\b", words):
        return "Would you prefer to leave that open for now?"
    return "Would you like to stick with that or try another option?"


def _delivery(tags: dict[str, str], span: FinalSpan | None) -> str:
    if span is not None and span.affect_probs:
        return span_delivery(span)
    tone = tags.get("tone", "")
    if (tone == "happy" and tags.get("valence") == "neg") or (
        tone in {"sad", "fearful", "disgusted", "angry"} and tags.get("valence") == "pos"
    ):
        return "plain"
    return TONE_ACTION.get(tone, "plain")


@dataclass(frozen=True)
class ReplyTurn:
    clean: str
    words: str

    @classmethod
    def parse(cls, text: str) -> ReplyTurn:
        clean = " ".join(text.split()).replace("<|", "< |")
        words = " ".join(re.sub(r"[^\w':-]+", " ", clean.lower().replace("’", "'")).split())
        return cls(clean, words)

    def plan(self, action: str, reply: str = "") -> ReplyPlan:
        hint = _HINTS.get(action)
        rendered = f"{self.clean} [{hint}]" if hint and not reply else self.clean
        return ReplyPlan(action, rendered, reply)

    def protected(self, history: Sequence[str]) -> ReplyPlan | None:
        clean, words, plan = self.clean, self.words, self.plan
        if not words:
            return plan("plain")
        if "?" not in clean and _DECLINE.fullmatch(words):
            return plan("decline", "No problem.")
        request = _REQUEST_PREFIX.sub("", words)
        if _LITERAL.search(request):
            return plan("literal")
        if _HOLD.search(request):
            return plan("hold")
        if _EXPLICIT.search(words):
            return plan("confirm")
        if request.startswith("please "):
            return plan("literal")
        if source_reply := _no_source(clean, words, history):
            return plan("unknown", source_reply)
        if _FACT.search(request):
            return plan("answer")
        if _SELF_REPORT.search(words):
            return plan("plain")
        return None


def plan_reply(
    text: str,
    cue_suffix: str = "",
    *,
    history: Sequence[str] = (),
    span: FinalSpan | None = None,
) -> ReplyPlan:
    turn = ReplyTurn.parse(text)
    if protected := turn.protected(history):
        return protected
    clean, words, plan = turn.clean, turn.words, turn.plan
    tags = final_cue(text, cue_suffix)
    if not tags or (span is not None and span.evidence != "good"):
        return plan("plain")
    hesitant = tags.get("hesitation") == "high"
    urgent = tags.get("urgency") == "high"
    if urgent and hesitant:
        return plan("mixed")
    if urgent:
        return plan("brief")
    if (
        not _QUALIFIED.search(words)
        and not _QUESTIONS.search(words)
        and not re.search(r"[?]|[.!]\s", clean)
        and len(words.split()) <= 12
    ):
        proposed = history and _PROPOSAL.search(history[-1])
        if _CHOICE.search(words) and not _STATUS.search(words):
            if _check_choice(tags, span is not None and span.ranking_active):
                if not proposed:
                    return plan("tentative")
                if (
                    span is not None
                    and span.ranking_active
                    and not V5_STRONG_HESITATION <= span.hesitation_score <= 1
                ):
                    return plan("flexible")
                return plan("clarify", _choice_question(words))
            return plan("accept")
        if proposed and _OFFER.search(words):
            return plan("tentative" if hesitant else "plain")
    if hesitant:
        return plan("tentative")
    return plan(_delivery(tags, span))
