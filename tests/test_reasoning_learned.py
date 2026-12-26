import json
from dataclasses import replace
from pathlib import Path

import pytest

from inkling_duplex import reasoning_learned as learned
from inkling_duplex.reasoning import plan_reasoning as previous
from inkling_duplex.reasoning_binding import compile_roles
from inkling_duplex.reasoning_language import scan
from inkling_duplex.reasoning_quantity import Unsupported
from inkling_duplex.reasoning_roles import Model, assign, role_features

PRICE = "I have $9. Can I pay for four pens at $2.25 each?"
TIMER = "A timer starts at 2:12. It runs 32 minutes. Will it ring before 2:44?"
DATA = Path(__file__).resolve().parents[1] / "experiments" / "reasoning"


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (PRICE, "Yes, that's 9 dollars."),
        (PRICE.replace("four", "five"), "No, that's 11.25 dollars."),
        (TIMER, "No, the gap is 32 minutes."),
        (TIMER.replace("before", "by"), "Yes, the gap is 32 minutes."),
        (
            "I started with 36 apples. After I sold 18 apples, do I have at least 20 apples left?",
            "No, that's 18 apples.",
        ),
        ("I measured 815 grams today. Is that less than a kilogram?", "Yes, that's 815 grams."),
        ("I have 15 dollars and spend 2 dollars. How much money do I have left?", "That's 13 dollars."),
        ("Maya had 14 pumpkins and sold 4 pumpkins. How many pumpkins are left?", "That's 10 pumpkins."),
    ],
)
def test_additional_plans(question, answer):
    assert previous(question) is None
    assert learned.plan_reasoning(question).direct_reply == answer


@pytest.mark.parametrize(
    "question",
    [
        "I have 6 apples and a friend has 7 apples. How many do I have left?",
        "I have 7 bottles. We gave away 5 bottles. How many bottles do I have?",
        "Mia had 14 balloons and sold 4 balloons. How many balloons did Mia have?",
        "Mia had 14 balloons and sold 4 balloons. How many balloons did Mia sell?",
        "I started with 16 apples. After I sold 5 tickets, do I have at least 11 apples left?",
        "Maya had 14 pumpkins and sold 4 pumpkins. How many pears are left?",
        "At 9:00 I start a 45 minute movie. Will the meeting end by 9:50?",
        "If my class starts at 8:10 and lasts 30 minutes, do I have enough time to arrive by 8:50?",
        "I have a call from 9:00 to 9:30. Can I squeeze in twenty minutes of exercise?",
        "Would 3 baskets of 4 bottles fit in 20 bottles?",
        "Can you buy 3 tickets at $2 per ticket if I give you $6?",
        "I went for a ten minute run from 6:00 to 6:30. Did I go fast enough?",
        "Did I just say, is fifty plus five over ten?",
        "What I meant was I paid $5 for two tickets. Do I have at least $5 left?",
        "Can I afford that?",
        "I'd like you to remember this. I have $9. Can I pay for four pens at $2.25 each?",
        "I have $9, sorry, $4. Can I pay for four pens at $2.25 each?",
        "I have $9. Can I pay for four pens at $2.25 each plus tax?",
        "I have $9. Can I pay for four pens at $2.25 each tomorrow?",
        "I have $9. Can I pay for four pens at $2.25 each with a coupon?",
        "If the time is around 2:12, is it more than 32 minutes until 2:45?",
        "I have $9. Can I pay for four pens at two twenty five each?",
        "I have 3 boxes of 5 apples. Is that a total of at least 30 apples at",
        "Is is 60 dollars divided by 3 at least 30 dollars?",
        "I measured 815 grams today. Is that less than a kilogram if",
        "My a budget is 30 dollars. Can I afford 3 apples if each costs 5 dollars?",
        "Office@work I have $9. Can I pay for four pens at $2.25 each?",
    ],
)
def test_skip_unsupported_scope(question):
    assert learned.plan_reasoning(question) is None


def test_inputs_mask_all_amounts_and_directions():
    first = scan("I have 35 cards. I sold 9 cards. Do I have at least 23 cards remaining?")
    other = scan("I have two cards. I sold one card. Do I have fewer than four cards remaining?")
    assert first.facts != other.facts and first.relation != other.relation
    assert role_features(first) == role_features(other)
    assert assign(first, learned.default_model()) == assign(other, learned.default_model())


@pytest.mark.parametrize(
    ("question", "roles", "value"),
    [
        ("7:10 8:00 25 minutes 25 minutes", ("start", "end", "duration", "duration"), True),
        ("11 pens 7 pens 4 pens at least 15 pens", ("base", "increase", "decrease", "target"), False),
        ("$25 8 tickets $2 more than $9", ("base", "lots", "rate", "target"), False),
    ],
)
def test_typed_compositions_without_language_training(question, roles, value):
    s = scan(question)
    program = compile_roles(s, roles)
    s.check(program)
    assert program.run().verdict is value


def test_clarification_does_not_replace_numbers():
    assert learned.plan_reasoning(PRICE, alternatives=[PRICE]) == learned.plan_reasoning(PRICE)
    assert learned.plan_reasoning(PRICE, alternatives=[PRICE.replace("$9", "$8")]).action == "clarify"
    assert learned.plan_reasoning(PRICE, uncertain=True).action == "clarify"
    assert learned.plan_reasoning(PRICE, alternatives=["I don't know."]) is None
    assert learned.plan_reasoning(PRICE, alternatives=[PRICE] * 9) is None
    assert learned.plan_reasoning(PRICE, history=["I already bought one."]) is None
    assert learned.plan_reasoning(PRICE, final=False) is None
    binary = PRICE + " Just yes or no."
    assert learned.plan_reasoning(binary).direct_reply == "Yes."
    assert learned.plan_reasoning(binary, uncertain=True) is None
    assert learned.plan_reasoning(binary, alternatives=[PRICE]) is None


def test_absent_or_bad_model_is_not_an_answer(monkeypatch, tmp_path):
    path = tmp_path / "unavailable"
    monkeypatch.setattr(learned, "_MODEL", path)
    for content in (None, "broken", "{}", '{"format": "role_linear_v1"}', "[]"):
        if content:
            path.write_text(content)
        learned.default_model.cache_clear()
        assert learned.plan_reasoning(PRICE) is None
        assert learned.plan_reasoning("What is four plus two?").direct_reply == "That's 6."
    learned.default_model.cache_clear()


def test_threshold_can_only_abstain():
    model = learned.default_model()
    s = scan(PRICE)
    score = assign(s, model).confidence
    rejected = replace(model, threshold={"comparison": score})
    assert learned.decide(s, rejected).reason == "confidence"
    assert learned.decide(s, rejected, calibrated=False).result.verdict is True


def test_model_labels_are_closed():
    data = json.loads((DATA / "role_model.json").read_text())
    data["labels"][0] = "invoke"
    with pytest.raises(Unsupported):
        Model.from_data(data)
