import json
import re
from dataclasses import dataclass

from inkling_duplex.engine import PLAIN_ASSISTANT_PROMPTS, plan_turn
from inkling_duplex.llm import Turn

STEM = re.compile(
    r"^(?:who|when|what|which|where|how (?:many|much|old|long|tall|high|fast|far|large|wide|deep|thick|heavy))\b"
)
CONTEXT = re.compile(
    r"\b(?:i|my|mine|me|we|us|our|you|your|they|he|she|that|this|here|now|it|"
    r"should|could|would|can|might|will|want|feel|think|prefer|care|cares|friend|"
    r"right|again|really|okay|instead|then|if|about|supposed|better|best|worse|wrong|"
    r"time|happened|happening|options?|choices?|alternatives?|preferable|available|"
    r"today|tomorrow|tonight|next|last|spare|password|gate|platform|ticket|appointment|"
    r"booking|reservation|balance|meeting|delivery|departure|arrival|room|flight|port)\b"
)
INSTRUCTION = re.compile(
    r"\b(?:as|in|into|en|auf|using|via|with|without|only|alone|just|exactly|please|kindly|"
    r"answer|say|speak|give|tell|show|explain|include|output|repeat|respond|reply|"
    r"write|round|rounded|spell|spelled|translate|translated|list|ignore|format|formatted|"
    r"expressed|represented|rendered|converted|encoded|written|decimal|figures?|precision|"
    r"uppercase|lowercase|letters?|digits?|words?|sentences?|json|xml|csv|markdown|code)\b"
)
URGENT = re.compile(
    r"\b(?:quick\w*|fastest|asap|urgent\w*|immediately|emergency|help|need|danger|"
    r"call|911|999|112|nearest|hospital|ambulance|fire|smoke|flood|chok\w*|blood|bleed\w*|hurt)\b"
)
ATTRIBUTE = re.compile(
    r"terminal=(?:rise|fall|flat|unknown)|length=(?:short|usual|long|unknown)|"
    r"rate=(?:slower|stable|faster|unknown)|energy=(?:quiet|loud)|"
    r"tone=(?:neutral|calm|happy|sad|angry|fearful|disgusted|surprised)|"
    r"valence=(?:neg|pos)|arousal=(?:low|high)|(?:hesitation|urgency|appeal)=high|"
    r"(?:uncertain|cutoff|inhale|filler)=likely"
)
SPAN = re.compile(r"w([1-9][0-9]{0,3})(?:-w([1-9][0-9]{0,3}))?")
FOCUS = re.compile(r"emphasis=w([1-9][0-9]{0,3})\(([A-Za-z]+(?:'[A-Za-z]+)*)\)")
EVENT = re.compile(r"heard=(?:(?:laugh|filled_pause)@[0-9]{1,7}ms|filled_pause@w([1-9][0-9]{0,3}))")
WEAK = {"evidence=missing", "evidence=noisy", "evidence=overlap"}
KEEP = {"urgency", "appeal", "uncertain", "cutoff", "heard"}


def factual_question(text):
    text = text.strip().casefold().replace("’", "'")
    return (
        3 <= len(text.split()) <= 22
        and bool(STEM.match(text))
        and bool(re.fullmatch(r"[a-z0-9' &-]+\?", text))
        and not any(pattern.search(text) for pattern in (CONTEXT, INSTRUCTION, URGENT))
    )


def delivery_fields(text, cue):
    words = text.split()
    prefix = json.dumps(" ".join(words), ensure_ascii=False) + " "
    if not words or not isinstance(cue, str) or not cue.startswith(prefix) or len(cue) > len(prefix) + 1024:
        return None
    parts = cue[len(prefix):].split(" ; ")
    if len(parts) > 2:
        return None
    fields = set()
    for position, part in enumerate(parts):
        tokens = part.split(" ")
        if position == len(parts) - 1:
            if event := EVENT.fullmatch(tokens[-1]):
                if event[1]:
                    index = int(event[1])
                    if index > len(words) or not re.fullmatch(
                        r"u+h*m+|u+h+|e+r+(?:m+)?", words[index - 1].casefold().strip(".,?!…;:")
                    ):
                        return None
                fields.add("heard")
                tokens.pop()
            if tokens and (focus := FOCUS.fullmatch(tokens[-1])):
                index = int(focus[1])
                if index > len(words) or len(focus[2]) > 40:
                    return None
                if words[index - 1].strip('.,!?:;"“”()').replace("’", "'") != focus[2]:
                    return None
                fields.add("emphasis")
                tokens.pop()
        if len(tokens) == 1 and tokens[0] in WEAK:
            continue
        if not tokens or tokens.pop() != "evidence=good":
            return None
        if tokens and (span := SPAN.fullmatch(tokens[0])):
            if not int(span[1]) <= int(span[2] or span[1]) <= len(words):
                return None
            tokens.pop(0)
        keys = {token.partition("=")[0] for token in tokens}
        if len(keys) != len(tokens) or not all(ATTRIBUTE.fullmatch(t) for t in tokens):
            return None
        fields.update(keys)
    return fields


@dataclass(frozen=True)
class RoutedReply:
    turns: list[Turn]
    direct: str
    route: str


def route_question(settings, history, span=None, *, check=None, decision=None, enabled=False, local_delivery=False):
    if type(enabled) is not bool or type(local_delivery) is not bool:
        raise TypeError("Explicit Boolean route and local provenance required")
    if not enabled or settings.reply_policy != "guarded" or not history or history[-1].role != "user":
        return RoutedReply(*plan_turn(settings, history, span, check=check, decision=decision), "unchanged")
    user = history[-1]
    text = user.text.replace("<|", "< |")
    fields = delivery_fields(text, user.cue_suffix) if local_delivery and text == user.text else None
    clean = history if fields is not None else [*history[:-1], Turn("user", text)]
    turns, direct = plan_turn(settings, clean, span, check=check, decision=decision)
    if direct:
        return RoutedReply(turns, direct, "direct")
    if fields is None:
        return RoutedReply(turns, "", "no_trusted_cue")
    if (len(history) != 1 or settings.system not in PLAIN_ASSISTANT_PROMPTS
            or settings.planner or settings.check or check is not None):
        return RoutedReply(turns, "", "context")
    if KEEP.intersection(fields):
        return RoutedReply(turns, "", "voice")
    if not factual_question(text):
        return RoutedReply(turns, "", "guarded")
    return RoutedReply([Turn("user", text)], "", "plain")
