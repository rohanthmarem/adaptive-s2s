import json
import re

from policy_spoken_question import RoutedReply, route_question

NAME = r"(?:[A-Z][a-z]{1,30}|[A-Z]{2,9})"
ENTITY = rf"(?:[Tt]he )?{NAME}"
RELATION = re.compile(
    rf"(?:[Ww]ho (?:wrote|composed|directed|painted|invented|founded|discovered|designed|created) "
    rf"(?:the (?:book|novel|film|movie|opera|song|play) )?{ENTITY}"
    rf"|[Ww]hat (?:is|was) the (?:capital|currency|population|area|population density|official language) of {ENTITY}"
    rf"|[Ww]ho (?:is|was) the (?:founder|president|prime minister|author|director|composer) of {ENTITY}"
    rf"|[Ww]hat does [A-Z]{{2,9}} stand for"
    rf"|[Hh]ow (?:long|tall|high|deep|wide) is (?:the )?(?:Mount|Lake|River) {NAME}"
    rf"|[Ww]h(?:en|ere) was {ENTITY}(?: {NAME}){{0,3}} (?:founded|established|built|published|released|invented)"
    rf"|[Ww]h(?:en|ere) was {NAME}(?: {NAME}){{1,3}} born"
    rf"|[Ww]hen did {NAME}(?: {NAME}){{1,3}} die)\?"
)
UNMARKED = re.compile(
    r"evidence=missing|w[1-9][0-9]{0,3}(?:-w[1-9][0-9]{0,3})? terminal=(?:fall|flat) "
    r"length=usual rate=stable (?:tone=neutral )?evidence=good"
)


def unmarked(user, span=None):
    _, end = json.JSONDecoder().raw_decode(user.cue_suffix)
    fields = user.cue_suffix[end + 1:]
    if not UNMARKED.fullmatch(fields):
        return False
    if span is None:
        return True
    serialize = getattr(span, "to_compact_str", None)
    return callable(serialize) and serialize() == fields


def selective_question(settings, history, span=None, *, check=None, decision=None, enabled=False, local_delivery=False):
    result = route_question(
        settings, history, span, check=check, decision=decision, enabled=enabled, local_delivery=local_delivery
    )
    if result.route != "plain":
        return result
    user = history[-1]
    if not unmarked(user, span):
        return RoutedReply([user], "", "voice")
    if not settings.use_prosody or not RELATION.fullmatch(user.text):
        return RoutedReply([user], "", "guarded")
    return result
