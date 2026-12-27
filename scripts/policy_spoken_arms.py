import json
import re

from inkling_duplex.engine import plan_turn
from inkling_duplex.llm import Turn, render_prompt
from inkling_duplex.policy import final_cue

ARMS = ("text", "guarded", "anchored", "compact")
SCOPE = re.compile(
    r"^(?:(?:um|uh|so|well|okay|hey)[,\s]+)?"
    r"(who|where|when|what|which|how many|how old|how much|how long|how far)\b",
    re.I,
)
REQUEST = re.compile(
    r"\b(?:you|i|me|we|us|my|our|your|please|only|explain|translate|say|list|"
    r"repeat|spell|include|ignore|instead|reply|respond|give|answer|json|format|"
    r"story|according|suppose|quote|language of your|without|asked|tell|steps?)\b|"
    r"[?!;]\s*\S|<\||[\r\n]",
    re.I,
)
FORMS = {"who": "name", "where": "place", "when": "date", "what": "fact", "which": "answer"}


def answer_hint(text):
    match = SCOPE.match(text)
    if not match or not 4 <= len(text.split()) <= 24 or REQUEST.search(text):
        return ""
    kind = FORMS.get(match[1].lower(), "number")
    return (
        f" For this factual question, lead with the requested {kind} in one short sentence. "
        "If unsure, say so. Never discuss how the speaker sounds."
    )


def speech_hint(heard, cue):
    tags = final_cue(heard, cue)
    if tags.get("urgency") == "high":
        return " Be especially brief."
    if tags.get("hesitation") == "high":
        return " Keep the delivery gentle."
    return ""


def prepare(settings, heard, cue, arm):
    if arm not in ARMS:
        raise ValueError("Unknown spoken arm")
    if not heard:
        return {"source": "silent", "prompt": "", "direct": ""}
    if "<|" in heard:
        raise ValueError("Unexpected control sequence in ASR")
    spoken, _ = json.JSONDecoder().raw_decode(cue)
    if spoken != " ".join(heard.split()):
        raise ValueError("Delivery belongs to a different transcript")
    decision = {}
    user = Turn("user", heard, "" if arm == "text" else cue)
    turns, direct = plan_turn(settings, [user], decision=decision)
    if direct:
        return {**decision, "prompt": "", "direct": direct}
    system = settings.system
    if arm in ("anchored", "compact") and (hint := answer_hint(heard)):
        system += hint
        if arm == "compact":
            system += speech_hint(heard, cue)
            turns = [Turn("user", heard)]
    prompt = render_prompt(system, turns, effort=settings.effort)
    return {**decision, "prompt": prompt, "direct": ""}
