import operator
from datetime import datetime, timedelta
from itertools import product

import pytest

from inkling_duplex.reasoning import plan_reasoning


@pytest.mark.parametrize(
    ("text", "reply"),
    [
        ("What's eight times seven?", "That's 56."),
        ("Hey, what is twenty-five plus nineteen?", "That's 44."),
        ("What is five minus nine?", "That's minus 4."),
        ("What's the sum of twenty and nine?", "That's 29."),
        ("Is twelve divided by four equal to one plus two?", "Yes, that's 3."),
        ("What is two thousand and thirty minus seven?", "That's 2023."),
        ("Can you calculate a quarter of 24?", "That's 6."),
        ("Does 50 percent of eighty equal forty?", "Yes, that's 40."),
        ("Is eight times 4 more than 30? Just yes or no.", "Yes."),
        ("What is 36 split three ways?", "That's 12."),
        ("Can you tell me what 12.50 divided by 5 is?", "That's 2.5."),
        ("What's twenty percent of forty dollars?", "That's 8 dollars."),
        ("Is 9 times 8 more than 72?", "No, that's 72."),
        ("Is twenty plus forty at least sixty?", "Yes, that's 60."),
        ("Is $4.75 plus 25 cents under five dollars?", "No, that's 5 dollars."),
        ("Is five dollars plus two dollars at most seven dollars?", "Yes, that's 7 dollars."),
        (
            "I have 35 dollars and spend 6 dollars. Will I have at least 30 dollars left?",
            "No, that's 29 dollars.",
        ),
        ("If I have a liter and use 250 ml, how much is left?", "That's 750 milliliters."),
        ("Do four tickets at $12 each cost more than $45?", "Yes, the subtotal is 48 dollars."),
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
        ("What time is it 25 minutes after 4:50 pm?", "That's 5:15 PM."),
        ("What time is 25 minutes before 8:50?", "That's 8:25."),
        ("What time is 15 minutes before noon?", "That's 11:45 AM."),
        ("How much time is there from ten thirty AM to eleven AM?", "That's 30 minutes."),
        (
            "My bus arrives at 07:05. My class starts at 07:15. Is the gap more than ten minutes?",
            "No, the gap is 10 minutes.",
        ),
        ("Is there a 20-minute gap between 10:35 and 10:55?", "Yes, that's 20 minutes."),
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
        "What is 7/11?",
        "What is one hundred and plus 3?",
        "What is six dollars 100 cents minus 5 dollars?",
        "Is 75 grams more than or equal to an hour?",
        "Is a pound less than sixteen ounces?",
        "What is 7.5 feet 3 inches in feet?",
        "How many liters between nine and ten?",
        "What time is 4:00 pm in Istanbul?",
        "How many minutes from 8.0 to 9.0 PM?",
        "How many minutes from 8:11 am to 10:45 am tomorrow?",
        "If I have 20 dollars and spend twenty minutes, is that enough?",
        "I have 20 dollars and want to spend 15. Can I buy it?",
        "I have $10 and spend $5. Do I have $1 left?",
        "My next class ends at 15:00. My next class starts at 15:15. Will I have 10 minutes between classes?",
        "My first class ends at 11:00. My first class starts at 11:15. How long in between?",
        "I have 20 dollars and spend 10 dollars. Could you send it?",
        "Are three tickets at five dollars including taxes under $20?",
        "Is 4.5 tickets at $10 each under $60?",
        "Are three things at 5 grams each under 30 dollars?",
        "If I have twenty dollars and spend thirty dollars how much do I have left?",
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
    assert plan_reasoning(text, alternatives=["Is fifty plus eight more than ten?"]).action == "clarify"
    assert plan_reasoning(text, alternatives=["Is fifteen minus eight more than ten?"]).action == "clarify"
    assert plan_reasoning(text, alternatives=["Please don't answer that."]) is None
    assert plan_reasoning(text, uncertain=True).action == "clarify"
    assert plan_reasoning(text + " Just yes or no.", uncertain=True) is None
    assert plan_reasoning(text, alternatives=[text] * 9) is None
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


def test_comparisons_match_datetime_arithmetic_across_hour_boundaries():
    relations = {
        "more than": operator.gt,
        "at least": operator.ge,
        "exactly": operator.eq,
        "at most": operator.le,
        "less than": operator.lt,
    }
    for hour, minute, duration, gap, relation in product(
        (6, 11, 17), (2, 46), (13, 77), (0, 1, 14, 15, 16), relations
    ):
        start = datetime(2026, 1, 9, hour, minute)
        end = start + timedelta(minutes=duration + gap)
        text = (
            f"The interview begins at {start:%H:%M} and runs for {duration} minutes. "
            f"The show begins at {end:%H:%M}. Is the gap {relation} fifteen minutes?"
        )
        verdict = "Yes" if relations[relation](gap, 15) else "No"
        unit = "minute" if gap == 1 else "minutes"
        assert plan_reasoning(text).direct_reply == f"{verdict}, the gap is {gap} {unit}."


def test_decimal_boundaries_are_exact_and_never_rounded_for_speech():
    for price in range(1, 101):
        text = f"Is {price / 100:.2f} dollars plus {100 - price} cents exactly a dollar?"
        assert plan_reasoning(text).direct_reply == "Yes, that's 1 dollar."
    assert plan_reasoning("Is 0.1 plus 0.2 greater than 0.3?").direct_reply == "No, that's 0.3."
    assert plan_reasoning("What is one divided by three?") is None


@pytest.mark.parametrize(
    "instruction", ["not", "except", "actually", "maybe", "tomorrow", "ignore", "only", "stop"]
)
def test_unconsumed_modifiers_never_trigger_a_partial_answer(instruction):
    for prompt in (
        "What is eighteen plus seven",
        "Is a liter more than 999 milliliters",
        "Our call ends at 15:30 and our train leaves at 15:48 will we have 20 minutes",
    ):
        assert plan_reasoning(prompt).action == "answer"
        words = prompt.split()
        for index in range(len(words) + 1):
            modified = " ".join([*words[:index], instruction, *words[index:]])
            assert plan_reasoning(modified) is None
