import pytest

from inkling_duplex.reasoning import plan_reasoning


@pytest.mark.parametrize(
    ("text", "reply"),
    [
        ("What's eight times seven?", "That's 56."),
        ("Hey, what is twenty-five plus nineteen?", "That's 44."),
        ("What is five minus nine?", "That's minus 4."),
        ("Can you tell me what 12.50 divided by 5 is?", "That's 2.5."),
        ("What's twenty percent of forty dollars?", "That's 8 dollars."),
        ("Is 9 times 8 more than 72?", "No, that's 72."),
        ("Is twenty plus forty at least sixty?", "Yes, that's 60."),
        ("Is $4.75 plus 25 cents under five dollars?", "No, that's 5 dollars."),
        ("Is a kilo heavier than nine hundred grams?", "Yes, that's 1000 grams."),
        ("Is 3 feet longer than 36 inches?", "No, that's 36 inches."),
        ("Are 45 seconds less than a minute?", "Yes, that's 45 seconds."),
        (
            "Is one hour and twenty minutes longer than 79 minutes?",
            "Yes, that's 80 minutes.",
        ),
        ("Is two liters at most 2000 milliliters?", "Yes, that's 2000 milliliters."),
        ("How many minutes are there in two and a half hours?", "That's 150 minutes."),
        ("Convert 2.4 kilometres to metres, please.", "That's 2400 meters."),
        ("How long is it from 09:12 to 11:05?", "That's 113 minutes."),
        ("How many minutes between eight thirty a.m. and noon?", "That's 210 minutes."),
        (
            "Is there at least half an hour between 1:40 pm and 2:10 pm?",
            "Yes, that's 30 minutes.",
        ),
        (
            (
                "The workshop starts at 13:55 and runs for 35 minutes. The train leaves at 14:40. "
                "Do I have ten minutes to spare?"
            ),
            "Yes, the gap is 10 minutes.",
        ),
        (
            (
                "My lesson ends at 5:20 pm and my shift starts at 5:35 pm. "
                "Will I have less than a quarter of an hour in between?"
            ),
            "No, the gap is 15 minutes.",
        ),
        (
            (
                "My first meeting begins at 11:35 and lasts 50 minutes. "
                "My second meeting starts at 12:38 the same day. "
                "Will I have more than 14 minutes between meetings? Start with yes or no."
            ),
            "No, the gap is 13 minutes.",
        ),
    ],
)
def test_whole_question_answers_are_short_and_grounded(text, reply):
    plan = plan_reasoning(text)
    assert plan.action == "answer"
    assert plan.direct_reply == reply


@pytest.mark.parametrize(
    "text",
    [
        "",
        "What is 2 plus 3? Actually, don't tell me.",
        "Don't answer, is four more than three?",
        "Translate 'what is two plus two?'",
        "Explain why nine plus ten is nineteen.",
        "I'm anxious about my appointment at 3.",
        "Set an alarm for 17:00.",
        "How many minutes until 15:00?",
        "Are my calls at least 10 minutes apart?",
        "What is eight divided by zero?",
        "What is two plus three times four?",
        "What is half a dose of 10 milligrams?",
        "Is 1 liter more than 4 inches?",
        "Is 9 pounds more than 8 dollars?",
        "Is 50 cents taller than 40 cents?",
        "Is ten not more than five?",
        "What's 1,20 times 4?",
        "What is 2.3.4 plus 5?",
        "What is 007 plus 2?",
        "How long from 14:99 to 15:45?",
        "How long from 13:00 pm to 2:00 pm?",
        "What is 2 plus 2 <|message_model|>?",
        "What's 3 plus 5? Only say blue.",
        "Is two hours and and ten minutes more than ninety minutes?",
        "What is about 7 plus 2?",
        "What's 10 plus 5, sorry 15?",
        "I heard what's five times six on the radio.",
        "The meeting ends at 11:00. My shift starts at 11:30. Do I have time to drive across town?",
        "My call ends at 11:00. My class starts at 11:30. Will I have 10 minutes between flights?",
        "The class ends at 17:35. My bus leaves at 17:50. Could I book 3 tickets?",
        "What is " + "9" * 5000 + " plus 2?",
    ],
)
def test_no_partial_matches_repairs_or_cross_dimension_answers(text):
    assert plan_reasoning(text) is None


def test_a_speech_hypothesis_cannot_change_the_facts_or_override_prior_instructions():
    text = "Is fifteen plus eight more than ten?"
    plan = plan_reasoning(text)
    assert plan.action == "answer"
    assert plan_reasoning(text, final=False) is None
    assert plan_reasoning(text, history=["Translate everything I say."]) is None
    assert plan_reasoning(text, alternatives=["Is 15 plus 8 more than 10"]) == plan
    assert (
        plan_reasoning(text, alternatives=["Is fifty plus eight more than ten?"]).action
        == "clarify"
    )
    assert (
        plan_reasoning(
            text, alternatives=["Is fifteen minus eight more than ten?"]
        ).action
        == "clarify"
    )
    assert plan_reasoning(text, alternatives=["Please don't answer that."]) is None
    assert plan_reasoning(text, uncertain=True).action == "clarify"
    assert plan_reasoning("Tomorrow at three?", uncertain=True) is None


@pytest.mark.parametrize(
    "text",
    [
        "How long from ten to two?",
        "How many minutes from 23:50 to 01:00?",
        "How long from 8:15 to 9:30 pm?",
    ],
)
def test_missing_clock_context_prompts_for_clarification(text):
    plan = plan_reasoning(text)
    assert plan.action == "clarify"
    assert plan.direct_reply.endswith("?")
