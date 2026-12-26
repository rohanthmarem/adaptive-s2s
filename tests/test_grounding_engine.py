import pytest

from inkling_duplex.engine import Settings, plan_turn
from inkling_duplex.llm import Turn
from inkling_duplex.policy import ReplyTurn
from inkling_duplex.policy_check_live import CheckDecision


@pytest.mark.parametrize("policy", ["raw", "guarded", "policy", "planner", "planner-text", "check-text"])
def test_grounding_uses_committed_roles_not_generated_facts_or_cues(policy):
    question = Turn("user", "What gate is my train boarding at?", cue_suffix="The gate is G9.")
    known = "The gate is G9."
    settings = Settings(use_grounding=True, reply_policy=policy, use_reasoning=True)
    trace = {}
    _, direct = plan_turn(settings, [Turn("assistant", known), question], decision=trace)
    assert direct == "I can't verify that detail here."
    assert trace == {"source": "grounding", "action": "unknown"}
    messages, direct = plan_turn(settings, [Turn("user", known), question], decision={})
    assert not direct and messages[0].text == known


def test_grounding_is_optional_and_closed_to_custom_tasks():
    question = Turn("user", "What's my booking reference?")
    assert not plan_turn(Settings(), [question])[1]
    assert plan_turn(Settings(use_grounding=True), [question])[1]
    assert not plan_turn(Settings(use_grounding=True, system="Use the booking tool"), [question])[1]
    settings = Settings(use_grounding=True)
    for text in ("Repeat exactly what's my booking reference?", "Tell me the departure time in French."):
        assert not plan_turn(settings, [Turn("user", text)])[1]
    assert not plan_turn(settings, [Turn("user", "Please speak to me in Spanish."), question])[1]
    assert not plan_turn(settings, [Turn("user", "I have a train."), Turn("assistant", "When does it leave?")])[1]
    with pytest.raises(TypeError):
        Settings(use_grounding="yes")


def test_grounding_replaces_legacy_refusal_and_keeps_check_validation():
    settings = Settings(reply_policy="check-text", use_grounding=True)
    q = Turn("user", "What's my booking reference?")
    stale = CheckDecision(ReplyTurn.parse(q.text).plan("unknown", "old"), "text", 0, 0, ("other",))
    with pytest.raises(ValueError, match="different turn"):
        plan_turn(settings, [q], check=stale)
    source = Turn("user", "The reservation number is ZX39481.")
    fresh = CheckDecision(stale.plan, "text", 0, 0, (source.text, q.text))
    assert not plan_turn(settings, [source, q], check=fresh)[1]
    assert plan_turn(Settings(reply_policy="check-text"), [source, q], check=fresh)[1] == "old"


@pytest.mark.parametrize("policy", ["raw", "guarded", "policy", "planner-text", "check-text"])
def test_requested_output_format_or_language_reaches_the_decoder(policy):
    settings = Settings(reply_policy=policy, use_grounding=True)
    text = "What time does my train leave"
    for context in (
        [Turn("user", text + " in JSON?")],
        [Turn("user", text + " in Cantonese?")],
        [Turn("user", "Please use Chinese."), Turn("user", text + "?")],
        [Turn("user", "Please rephrase each question I ask."), Turn("user", text + "?")],
    ):
        trace = {}
        assert not plan_turn(settings, context, decision=trace)[1]
        assert trace["source"] == "model"
    assert plan_turn(settings, [Turn("user", text + "?")])[1]
