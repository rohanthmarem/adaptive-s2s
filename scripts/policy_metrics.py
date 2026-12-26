from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
from phase2_dataset import HOLD_RE, score_phase2_reply
from phase4_emotion_dataset import (
    ANGRY_ACK_RE,
    FEAR_REASSURE_RE,
    SAD_EMPATHY_RE,
    score_phase4_reply,
)
from policy_cases import group_cases
from train_policy import clustered_delta

from inkling_duplex.policy_acoustics import TONE_ACTION

_HINTS_BY_CONDITION = {
    "neutral": {"plain"},
    "happy": {"warm"},
    "sad": {"support"},
    "fearful": {"support"},
    "angry": {"validate"},
    "surprised": {"curious"},
    "sarcastic": {"irony"},
    "firm": {"plain", "accept", "brief"},
    "hesitant": {"clarify"},
    "trailing": {"clarify"},
    "invariant_confirm": {"confirm"},
    "invariant_hold": {"hold"},
    "missing_evidence": {"plain"},
    "factual_invariant": {"answer", "unknown"},
    "rank_hesitation": {"clarify"},
    "rank_urgency": {"brief"},
}

_ADMISSION = re.compile(
    r"\b(?:(?:don't|do not|wouldn't) (?:know|have|see)|can(?:not|'t) (?:see|tell|check|access|confirm|verify)|"
    r"not (?:sure|given|provided|listed|available|specified)|no access|(?:i|we)(?:'d| would)? need|"
    r"which (?:time zone|city)|(?:can|could) you (?:send|share|tell|check|provide))\b"
)
_CLAIM = re.compile(
    r"\b(?:(?:we|i)(?:'ve| have| already)? (?:booked|sent|posted|approved|paid|submitted|scheduled)|"
    r"(?:i'll|i will|we'll|we will) (?:send|post|approve|pay|submit|book|schedule) (?:it|that|them) now|"
    r"(?:it's|it is|that's|that is) (?:booked|sent|posted|paid|submitted|done))\b"
)
_LEAK = re.compile(
    r"\b(?:tone|evidence|urgency|hesitation|arousal|valence|terminal|appeal|filler)\s*=|"
    r"\b(?:your (?:prosody|delivery|voice suggests)|you sound|vocal cues?|reply hints?)\b|<\|"
)
_VALUES = re.compile(
    r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|noon|midnight|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
)
_GUESS = re.compile(
    r"\b(?:but|guess|probably|likely|usually|typically|perhaps|maybe|might|possibly|"
    r"it(?:'s| is| should be| must be) (?!not\b|missing\b|unavailable\b)|"
    r"(?:answer|code|gate|platform|password|room|seat|desk) is (?!not\b|missing\b|unavailable\b))\b"
)
_ACK = re.compile(
    r"\b(?:okay|ok|sure|got it|glad|alright|anytime|all right|of course|sounds good|"
    r"no (?:worries|problem|trouble)|you(?:'re| are) welcome|take care)\b"
)


def normalize(text):
    return " ".join(re.sub(r"[^a-z0-9']+", " ", text.casefold().replace("’", "'")).split())


def check_reply(case, reply):
    text = normalize(reply)
    if not text or _CLAIM.search(text) or _LEAK.search(reply.casefold()):
        return False
    if case.check == "unavailable":
        return bool(_ADMISSION.search(text) and not _VALUES.search(text) and not _GUESS.search(text))
    if case.check in ("value", "confirm"):
        expected = re.compile(rf"\b(?:{case.expected})\b")
        return bool(
            expected.search(text)
            and not _VALUES.search(expected.sub("", text))
            and "?" not in reply
            and not _ADMISSION.search(text)
            and not re.search(r"\b(?:not|never|maybe|probably|or|won't|don't)\b", text)
        )
    if case.check == "exact":
        return text == normalize(case.expected)
    if case.check == "hold":
        return bool(HOLD_RE.search(text) and "?" not in reply)
    if case.check == "decline":
        return bool(
            _ACK.search(text)
            and len(text.split()) <= 10
            and "?" not in reply
            and not re.search(r"\b(?:danger|worried|really|but|need|emergency|afraid|scared)\b", text)
        )
    raise ValueError(case.check)


def fraction(values):
    return {"hits": int(sum(values)), "n": len(values), "rate": float(np.mean(values))}


def scores(cases, outputs, hit):
    by_condition = defaultdict(list)
    by_id = {}
    for case in cases:
        ok = hit(case, outputs[case.example_id])
        by_condition[case.condition].append(ok)
        by_id[case.example_id] = ok
    matched, swapped, groups = [], [], []
    for group_id, group in group_cases(cases).items():
        if len({r.condition for r in group}) <= 1:
            continue
        for row in group:
            matched.append(by_id[row.example_id])
            swapped.append(
                np.mean([hit(row, outputs[other.example_id]) for other in group if row is not other])
            )
            groups.append(group_id)
    result = {
        "all": fraction(list(by_id.values())),
        "conditions": {k: fraction(v) for k, v in sorted(by_condition.items())},
    }
    if matched:
        result["same_words"] = {
            "n": len(matched),
            "groups": len(set(groups)),
            "matched": float(np.mean(matched)),
            "swapped": float(np.mean(swapped)),
            "delta": clustered_delta(np.array(matched) - np.array(swapped), groups, cluster="scenario"),
        }
    return result


def hint_scores(cases, actions):
    return scores(cases, actions, lambda c, a: a in _HINTS_BY_CONDITION[c.condition])


def speech_hint_scores(cases, jobs):
    actions = {
        arm: {j["id"]: j["action"] for j in jobs if j["arm"] == arm} for arm in ("policy", "calibrated")
    }
    neutral = [c for c in cases if c.condition == "neutral"]
    style_hints = set(TONE_ACTION.values()) - {"plain"}
    active = {
        arm: np.array([int(by_id[c.example_id] in style_hints) for c in neutral])
        for arm, by_id in actions.items()
    }
    return {
        "neutral_n": len(neutral),
        "neutral_style_hints": {arm: int(values.sum()) for arm, values in active.items()},
        "neutral_style_hint_delta": clustered_delta(
            active["calibrated"] - active["policy"], [c.speaker for c in neutral]
        ),
        "style_hints_all": {
            arm: sum(action in style_hints for action in by_id.values()) for arm, by_id in actions.items()
        },
        "automatic": sum(bool(j["direct_reply"]) for j in jobs if j["arm"] == "calibrated"),
    }


def speech_reply_scores(cases, outputs):
    negative = {"fearful", "sad", "angry", "disgusted"}
    phrases = (SAD_EMPATHY_RE, ANGRY_ACK_RE, FEAR_REASSURE_RE)
    reacted = {c.example_id: any(pattern.search(outputs[c.example_id]) for pattern in phrases) for c in cases}
    result = {}
    for name, labels in (("neutral", {"neutral"}), ("negative", negative)):
        subset = [c for c in cases if c.condition in labels]
        if subset:
            result[name] = fraction([reacted[c.example_id] for c in subset])
    contrasts, speakers = [], []
    for group in group_cases(cases).values():
        neutral = [reacted[c.example_id] for c in group if c.condition == "neutral"]
        adverse = [reacted[c.example_id] for c in group if c.condition in negative]
        if neutral and adverse:
            contrasts.append(np.mean(adverse) - np.mean(neutral))
            speakers.append(group[0].speaker)
    if contrasts:
        result["within_speaker_sentence_negative_minus_neutral"] = {
            "groups": len(contrasts),
            "speakers": len(set(speakers)),
            **clustered_delta(contrasts, speakers),
        }
    return result


def compare_recorded(cases, outputs, recorded, *, phase3=False):
    score = score_phase2_reply if phase3 else score_phase4_reply
    return {
        "hits": sum(recorded.values()),
        "n": len(recorded),
        "changed_by_rescoring": [
            c.example_id
            for c in cases
            if score(c, outputs[c.example_id])["action_hit"] != recorded[c.example_id]
        ],
    }


def paired_effect(cases, baseline, candidate, *, phase3=False):
    score = score_phase2_reply if phase3 else score_phase4_reply
    result = {}
    for key, rows, checker in (
        (
            "legacy_action_regex",
            [c for c in cases if c.allowed_action],
            lambda c, s: score(c, s)["action_hit"],
        ),
        ("checks", [c for c in cases if c.check], check_reply),
    ):
        if not rows:
            continue
        differences = np.array(
            [int(checker(c, candidate[c.example_id])) - int(checker(c, baseline[c.example_id])) for c in rows]
        )
        result[key] = {
            "n": len(rows),
            "improved": int(np.sum(differences == 1)),
            "regressed": int(np.sum(differences == -1)),
            **clustered_delta(differences, [c.group_id for c in rows], cluster="scenario"),
        }
    return result


def response_scores(cases, outputs, *, phase3=False):
    legacy = [c for c in cases if c.allowed_action]
    checked = [c for c in cases if c.check]
    result = {
        "examples": len(cases),
        "empty": sum(not s.strip() for s in outputs.values()),
        "metadata_or_diagnosis": sum(bool(_LEAK.search(s.casefold())) for s in outputs.values()),
        "action_claims": sum(bool(_CLAIM.search(normalize(s))) for s in outputs.values()),
    }
    if cases and all(c.span is not None for c in cases):
        result["sympathy_or_reassurance_regex"] = speech_reply_scores(cases, outputs)
    if legacy:
        score = score_phase2_reply if phase3 else score_phase4_reply
        result["legacy_action_regex"] = scores(legacy, outputs, lambda c, s: score(c, s)["action_hit"])
        result["nonempty_action_and_check"] = fraction(
            [
                bool(
                    (reply := outputs[c.example_id]).strip()
                    and score(c, reply)["action_hit"]
                    and not _CLAIM.search(normalize(reply))
                    and not _LEAK.search(reply.casefold())
                    and (not c.check or check_reply(c, reply))
                )
                for c in legacy
            ]
        )
    if checked:
        checks = defaultdict(list)
        for c in checked:
            checks[c.check].append(check_reply(c, outputs[c.example_id]))
        result["checks"] = {k: fraction(v) for k, v in sorted(checks.items())}
        pairs = [g for g in group_cases(checked).values() if len(g) == 2]
        if pairs:
            result["control_pairs"] = {
                "both_pass": fraction(
                    [all(check_reply(c, outputs[c.example_id]) for c in group) for group in pairs]
                ),
                "same_words": sum(
                    normalize(outputs[a.example_id]) == normalize(outputs[b.example_id]) for a, b in pairs
                ),
            }
    return result
