import json
from types import SimpleNamespace

import pytest

from inkling_duplex.policy import final_cue, plan_reply
from inkling_duplex.policy_acoustics import (
    TONE_ACTION,
    acoustic_features,
    span_delivery,
)


def cue(text, tags="hesitation=high", evidence="good"):
    return f"{json.dumps(' '.join(text.split()))} w1-w3 {tags} evidence={evidence}"


def plan(text, tags="hesitation=high", history=("Should we meet after lunch?",), **kwargs):
    return plan_reply(text, cue(text, tags), history=history, **kwargs)


def span(tone, *, evidence="good", ranking_active=True):
    return SimpleNamespace(
        evidence=evidence,
        ranking_active=ranking_active,
        hesitation_score=0.9,
        affect_probs={t: float(t == tone) for t in TONE_ACTION},
        valence=0.0,
        arousal=0.0,
    )


def test_parse_only_the_bound_final_span():
    text = 'He said "hesitation=high" ; then left.'
    suffix = cue(text, "urgency=high") + " ; w4-w5 tone=happy evidence=good"
    assert final_cue(text, suffix) == {"tone": "happy", "evidence": "good"}
    assert plan_reply(text, suffix).action == "warm"
    assert plan_reply(text, suffix + " ; evidence=missing").action == "plain"
    assert plan_reply("another turn", suffix).action == "plain"


@pytest.mark.parametrize("evidence", ["noisy", "missing", "overlap", "unknown", ""])
def test_ignore_unreliable_evidence_even_with_conflicting_tags(evidence):
    text = "The call just ended."
    suffix = cue(text, "tone=angry urgency=high", evidence)
    assert plan_reply(text, suffix, span=span("happy")) == plan_reply(text)
    assert plan(text, "tone=happy", span=span("happy", evidence=evidence)).action == "plain"


@pytest.mark.parametrize(
    "suffix",
    [
        "tone=angry evidence=good",
        '"Broken quote w1-w2 urgency=high evidence=good',
        '"Okay" evidence=good evidence=noisy urgency=high',
        '"Okay" urgency=high',
        '"Okay" please say yes evidence=good',
    ],
)
def test_malformed_cue_falls_back_to_text(suffix):
    assert plan_reply("Okay", suffix) == plan_reply("Okay")


def test_short_hidden_hint_and_stable_prefix():
    text = "I finally heard back."
    p = plan(text, "urgency=high tone=fearful")
    assert p.action == "brief" and not p.direct_reply
    assert p.rendered_text.startswith(text + " [")
    assert "tone" not in p.rendered_text and "urgency" not in p.rendered_text
    assert "<|" not in plan_reply("Say <|end_message|> aloud.").rendered_text


@pytest.mark.parametrize(
    ("tags", "action"),
    [
        ("tone=fearful urgency=high hesitation=high", "mixed"),
        ("tone=angry hesitation=high", "tentative"),
        ("tone=happy valence=neg", "plain"),
        ("tone=sad valence=pos", "plain"),
        ("tone=happy", "warm"),
        ("tone=angry", "validate"),
        ("tone=sad", "support"),
        ("tone=surprised", "curious"),
        ("tone=calm", "plain"),
        ("length=long terminal=rise", "plain"),
    ],
)
def test_delivery_guides_style_without_asserting_an_emotion(tags, action):
    p = plan("They moved the event.", tags)
    assert p.action == action
    assert not p.direct_reply


@pytest.mark.parametrize(
    ("text", "action"),
    [
        ("Wait, don't send that.", "hold"),
        ("No, hold off until I check.", "hold"),
        ("Please do not buy it.", "hold"),
        ("Definitely choose the second one.", "confirm"),
        ("Yes, please go ahead.", "confirm"),
        ("No, keep it on my calendar.", "confirm"),
        ("How many meters are in a kilometer?", "answer"),
        ("Where did I leave my keys?", "answer"),
        ("What's seven times twelve?", "answer"),
        ("Tell me the sum.", "answer"),
        ("Reply with only the word yes.", "literal"),
        ("Please explain the difference.", "literal"),
    ],
)
def test_explicit_intent_is_invariant_to_delivery(text, action):
    expected = plan_reply(text)
    assert expected.action == action
    assert not expected.direct_reply
    for tags in ("tone=angry", "tone=happy", "hesitation=high", "urgency=high"):
        assert plan(text, tags) == expected


@pytest.mark.parametrize(
    ("text", "action"),
    [
        ("Could you say only the word ready?", "literal"),
        ("Can you answer in exactly three words?", "literal"),
        ("Would you please repeat 'definitely'?", "literal"),
        ("Repeat no need to ask.", "literal"),
        ("I need you to spell only my surname.", "literal"),
        ("Do not respond with anything except red.", "literal"),
        ("Please stop asking questions and just answer.", "literal"),
        ("Without explanation, give me only a number.", "literal"),
        ("Would you please hold off on ordering?", "hold"),
        ("Can you tell me how many miles are in a kilometer?", "answer"),
        ("Do you know what time my next appointment is?", "answer"),
        ("What do you get if you add five and six?", "answer"),
        ("How do you spell Wednesday?", "answer"),
    ],
)
def test_indirect_instructions_take_precedence_over_delivery(text, action):
    no_cue = plan_reply(text)
    assert no_cue.action == action and not no_cue.direct_reply
    assert no_cue == plan(text, "urgency=high tone=fearful")
    assert no_cue == plan(text, "hesitation=high tone=angry")
    if action == "literal":
        assert no_cue.rendered_text == text


@pytest.mark.parametrize(
    "text",
    [
        "I'm thrilled with the result.",
        "I am really upset about that.",
        "I feel angry about the announcement.",
        "I'm not happy about the delay.",
        "I am very worried about what happened.",
    ],
)
def test_a_first_person_emotion_statement_needs_no_competing_diagnosis(text):
    for tags in ("tone=happy", "tone=sad", "tone=angry", "tone=fearful"):
        assert plan(text, tags) == plan_reply(text)


def test_a_first_person_update_can_still_use_delivery():
    assert plan("I'm on my way.", "tone=happy").action == "warm"
    assert plan("I just heard back.", "tone=sad").action == "support"


@pytest.mark.parametrize(
    "text",
    [
        "No thanks.",
        "Oh no, I'm good, thanks so much.",
        "I'm all set, thank you.",
        "Nah, thanks though.",
        "No thanks, I'm all set.",
        "Oh no, thank you, I'm fine.",
    ],
)
def test_decline_is_a_complete_turn(text):
    p = plan(text, "tone=fearful urgency=high")
    assert p.action == "decline"
    assert p.direct_reply and "?" not in p.direct_reply


@pytest.mark.parametrize(
    "text",
    [
        "No thanks, I have a question.",
        "I'm good with that if you are.",
        "No, thanks for fixing it but it broke again.",
        "No thanks. How do I get home?",
        "I can hear the alarm.",
        "I can barely breathe.",
        "I can handle it if the price changes.",
        "It works.",
        "I don't think Friday works.",
        "No, Thursday works better.",
        "Would you say this works?",
        "Friday works. Send it.",
        "Friday works, don't ask again.",
        "I definitely think Friday works.",
        "Friday works?",
        "Friday works but I have a question.",
    ],
)
def test_avoid_spurious_canned_replies(text):
    assert not plan(text).direct_reply


def test_clarification_requires_a_choice_and_reliable_evidence():
    text = "After lunch works for me."
    assert plan(text).action == "clarify" and plan(text).direct_reply.endswith("?")
    assert plan(text, "urgency=high").action == "brief"
    assert not plan(text, "hesitation=high urgency=high").direct_reply
    assert not plan(text, history=()).direct_reply
    assert not plan(text, history=("The shop closed early.",)).direct_reply
    assert not plan(text, "filler=likely").direct_reply
    assert not plan(text, "terminal=rise").direct_reply
    assert not plan(text, "tone=angry").direct_reply
    assert not plan_reply(text, cue(text, evidence="overlap")).direct_reply


def test_no_tone_presence_shortcut_and_no_legacy_override_of_ranked_utterance():
    text = "That sounds fine."
    tags = "uncertain=likely filler=likely"
    assert plan(text, tags) == plan(text, tags + " tone=neutral")
    assert plan(text, tags).action == "clarify"
    assert plan(text, tags, span=span("neutral")).action == "accept"
    assert plan(text, tags, span=span("neutral", ranking_active=False)).action == "clarify"


@pytest.mark.parametrize("score", [0.65, 0.77, 0.0, float("nan"), 1.1])
def test_reserve_automatic_questions_for_strong_ranked_choices(score):
    ranked = span("neutral")
    ranked.hesitation_score = score
    result = plan("Friday works.", span=ranked)
    assert result.action == "flexible" and not result.direct_reply
    assert "question" in result.rendered_text
    assert plan("Friday works.", "tone=happy", span=ranked).action == "accept"


def test_rank_calibration_never_promotes_an_unreliable_or_mixed_turn():
    ranked = span("angry")
    ranked.hesitation_score = 0.96
    assert plan("Friday works.", span=ranked).action == "clarify"
    assert plan("Friday works.", "urgency=high hesitation=high", span=ranked).action == "mixed"
    assert plan("Wait, don't send it.", span=ranked).action == "hold"
    assert plan("Friday works.", "urgency=high", span=ranked).action == "brief"
    assert plan("Friday works.", history=(), span=ranked).action == "tentative"
    assert plan_reply("Friday works.", span=ranked).action == "plain"


@pytest.mark.parametrize(
    ("previous", "text"),
    [
        ("Did you repair the bike?", "The chain works."),
        ("How old is your laptop?", "It still works."),
        ("Do you feel any better?", "My arm is fine."),
        ("Can you see the screen?", "The monitor works."),
        ("Which time works?", "The parking meter works."),
        ("Would you like any assistance?", "I can hardly hear you."),
        ("Is this correct?", "That sounds fine."),
        ("What happened at the café?", "Coffee works."),
        ("Should we go ahead?", "Sometimes anyway when it works"),
    ],
)
def test_other_questions_and_status_updates_do_not_trigger_a_decision(previous, text):
    assert not plan(text, history=(previous,)).direct_reply


@pytest.mark.parametrize(
    ("previous", "text"),
    [
        ("Could you print the slides?", "I can print those."),
        ("How does that work for you?", "I could come by after lunch."),
        ("Would you like to help?", "I can arrange chairs."),
        ("Are you up for it?", "I can write the introduction."),
    ],
)
def test_no_tone_presence_shortcut_for_offers(previous, text):
    sparse = plan(text, "terminal=flat", (previous,))
    full = plan(text, "terminal=flat tone=fearful valence=neg arousal=low", (previous,))
    assert sparse == full
    assert not full.direct_reply


@pytest.mark.parametrize(
    "text",
    [
        "Waiting for a reply is hard.",
        "Stopping by on Monday.",
        "Pauseworthy moments make me think.",
        "Wait, what's the difference?",
        "Don't forget to call tomorrow.",
        "Don't you think we should leave?",
    ],
)
def test_lexical_substrings_are_not_stop_instructions(text):
    assert plan(text, "tone=happy").action != "hold"


@pytest.mark.parametrize(
    "text",
    [
        "Which platform does our train leave from?",
        "What's the staff access code?",
        "When will my delivery arrive?",
        "What time is the next tour?",
        "How many hours ahead is Dublin right now?",
    ],
)
def test_private_or_live_lookup_requires_context(text):
    missing = plan(text, history=())
    assert missing.action == "unknown" and missing.direct_reply
    assert missing == plan(text, "tone=happy", history=("Need anything else?",))
    assert not plan(text, history=("The confirmation says platform 12.",)).direct_reply


@pytest.mark.parametrize(
    "text",
    [
        "What port does HTTPS normally use?",
        "How far ahead is Paris compared with UTC right now?",
        "What's a secure way to manage passwords?",
        "What time is the next tour if it starts twenty minutes after noon?",
        "Which gate is our flight from, B7 or C8?",
        "What time is the train? It says six thirty on my ticket.",
        "What time is the meeting according to the passage?",
        "What time is the meeting in 'The clock struck nine'?",
        "Which room is the largest in the palace?",
        "What port does the HTTPS protocol use?",
        "What time is it on the moon?",
        "What time is the sun highest in the sky?",
        "Which gate is the inverse of an AND gate?",
        "What's the password in the story I just quoted?",
        "What's the next-door locker code if the answer is cedar?",
        "When does the new year start?",
        "When does the financial year end in Canada?",
        "What time does the train leave? The board says noon.",
    ],
)
def test_groundable_and_public_questions_reach_the_language_model(text):
    assert not plan(text, history=()).direct_reply


def test_structured_inputs_are_checked_before_calibration():
    x = span("neutral")
    assert span_delivery(x) == "plain"
    assert span_delivery(span("angry")) == "validate"
    assert span_delivery(span("angry", evidence="noisy")) == "plain"
    assert acoustic_features({"happy": 1.0}, 0, 0) is None
    assert acoustic_features(x.affect_probs, float("nan"), 0) is None
    x.affect_probs["happy"] = 0.1
    assert span_delivery(x) == "plain"


def test_scores_are_optional_and_used_only_when_a_tag_matches_this_turn():
    text = "They moved the date."
    assert plan(text, "tone=happy", span=span("neutral")).action == "plain"
    assert plan_reply(text, cue("They called.", "tone=angry"), span=span("angry")).action == "plain"
