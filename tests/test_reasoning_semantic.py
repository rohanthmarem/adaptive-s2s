from fractions import Fraction

import pytest

from inkling_duplex.reasoning import plan_reasoning
from inkling_duplex.reasoning_program import Program
from inkling_duplex.reasoning_quantity import DOLLAR, MINUTE, Quantity, Unsupported
from inkling_duplex.reasoning_semantic import analyze


@pytest.mark.parametrize(
    ("text", "verdict", "amount"),
    [
        ("The drill starts at 14:10 and takes 28 minutes. Will it be finished by 14:38?", True, "28 minutes"),
        (
            "My deadline is 6:20 pm. If I start at 5:50 pm and it takes 30 minutes, will I finish before the deadline?",
            False,
            "30 minutes",
        ),
        (
            "The ferry is at 3:20 pm and it's 2:46 pm now. Is that more than 34 minutes away?",
            False,
            "34 minutes",
        ),
        (
            "It's twenty past three. My class starts at ten to four. Have I got half an hour?",
            True,
            "30 minutes",
        ),
        ("Between 16:18 and 17:06, is there enough time for a 49 minute workout?", False, "48 minutes"),
        ("Is 40 minutes enough time for a 25-minute walk and then a 15-minute break?", True, "40 minutes"),
        (
            "My break is from 11:40 pm to 12:12 am the next day. Is it less than 35 minutes?",
            True,
            "32 minutes",
        ),
        (
            "The bus leaves at 16:30. I can start at 15:40. The walk takes 35 minutes. Will I have fifteen minutes left?",
            True,
            "15 minutes",
        ),
        (
            "I start at 08:40 and work for 35 minutes. If I then walk for 12 minutes, do I have at least ten minutes before my 09:36 class?",
            False,
            "9 minutes",
        ),
        ("Is negative twelve plus nine less than minus two?", True, "minus 3"),
        ("Would four lots of eight come to exactly 32?", True, "32"),
        ("Is 2,100 milliliters at most 2.05 liters?", False, "2100 milliliters"),
        ("Does twenty percent of forty dollars come to eight dollars?", True, "8 dollars"),
        (
            "I have 6 packs of 8 napkins. Will that cover twelve guests if each guest needs four?",
            True,
            "48 napkins",
        ),
        (
            "Would six cartons of 12 eggs be enough for 25 cakes if each cake takes three eggs?",
            False,
            "72 eggs",
        ),
        (
            "I have 28 marbles. I give away 9 marbles and then get 2 more marbles. Do I have at least 22 marbles left?",
            False,
            "21 marbles",
        ),
        ("Will four tables with 6 seats each have room for 25 guests?", False, "24 seats"),
        ("My budget is 30 dollars. Will 5 notebooks at $6 each fit my budget?", True, "30 dollars"),
        ("Is one kilometer plus 50 meters farther than 1,050 meters?", False, "1050 meters"),
    ],
)
def test_roles_compose_with_reordered_anchors_and_operators(text, verdict, amount):
    trace = analyze(text)
    assert trace.program, trace.reason
    conclusion = trace.program.run()
    assert conclusion.verdict == verdict
    assert conclusion.evidence.spoken() == amount


@pytest.mark.parametrize(
    "text",
    [
        "My appointment starts at 14:10, usually lasts 20 minutes. Can I be home by 14:45?",
        "My meeting ends at 1:45 and the plane leaves at 2:25. Do I have time to get there?",
        "My event ends at 5:00. The next starts at 5:30. Is 25 minutes enough time to travel?",
        "My trip takes 40 minutes. Can I arrive by 9:20?",
        "My bus arrives at 9:10 and the train arrives at 9:30. Could I catch it?",
        "My walk takes 5 or 15 minutes. Can I make it between 09:10 and 09:22?",
        "My shift is from 23:40 to 00:20. Is that long enough for 30 minutes?",
        "Walk for 30 minutes from 2:15 PM to 2:45 PM. Remind me then.",
        "I have a break from 08:10 to 08:50. Do I have fifteen minutes before my call?",
        "Is one half of 80 at most 41 but more than 35?",
        "I have 4 crates of 10 cans. Do I have at least 21 bottles?",
        "Do 9 packs of 2 bulbs cover nine lamps?",
        "Would 4 rows seating 3 each be enough for 12 guests in wheelchairs?",
        "Are six cartons of nine eggs enough for 18 meals if each meal needs three carrots?",
        "I have 23 pens. Jamie got 10 pens. Will I have at least 30 pens?",
        "Is negative zero point two times ten not equal to negative two?",
        "The price is $8 plus tax. Is $9 enough?",
        "I mean 500, not 50, milliliters. Is that half a liter?",
        "Is 1,50 grams greater than 10 grams?",
        "Is 8:30 pacific to 10:20 eastern at least an hour?",
        "Write down the words is ten greater than nine.",
        "I have eight shots. Does each kid get one if there are six kids?",
        "It took one hour and twenty minutes before lunch and 30 after. Is that over 2 hours?",
        "My interview starts at 4:20 and takes 40 minutes. Can you book a car for 5:00?",
        "If I have $20 and spend $5, should I save the rest?",
        "I didn't catch that. Is it true that 12 is less than 15?",
    ],
)
def test_independent_language_gate_does_not_infer_missing_or_contradictory_facts(text):
    trace = analyze(text)
    assert trace.program is None
    assert trace.reason


@pytest.mark.parametrize(
    "text",
    [
        "I have eight bottles. I use two bottles. Do I have at least four bottles and books?",
        "I have four cans and twelve apples. Do I have at least six cans?",
        "I have five apples and give one apple. Have I sold more than two apples?",
        "My 09:00 class is at 09:30. Do I have more than 25 minutes?",
        "My first exam ends at 6:00 am. My first exam starts at 6:45 am. Do I have 40 minutes left?",
        "My shift ends at 07:20. The bus leaves at 08:10. Do I have 30 minutes to walk there?",
        "I leave at 09:00 and my class starts at 10:30. Is there a 30 minute break for lunch later?",
        "It's 09:10. My lecture starts at 09:35. Is that at least 10 hours minutes?",
        "I have a meeting from 2:00 pm to 3:00 pm. Do I have fifteen minutes for the next train?",
        "My flight departs at 2:00 PM and arrives at 3:15 PM. Will I have more than 30 minutes free?",
        "I have a call from 09:00 to 10:00. Is there time for a 30 minute break?",
        "I have a meeting that starts at 13:00 and ends at 14:00. Will I have an hour left?",
        "Is thirty kilograms higher than 28 kilograms?",
        "Is 1 kilogram plus 100 g farther than 0.5 kg?",
        "Two plus three is less than six.",
        "The meeting ends at 9:10 and my ride is at 9:50. Do I have 40 minutes before work?",
        "Is 15 minutes enough for a 10-minute run and a shower?",
        "I have 30 tickets. Will I sell at least 20 tickets?",
        "The film begins at 17:30 and my next lesson lasts 20 minutes. Will it end by 18:10?",
        "The drive starts at 08:30 travel and takes 15 minutes. Can I arrive by 08:50?",
        "The show starts at 16:40 and lasts an hour. Will it be done go by 17:50?",
        "The walk starts at 09:10 away and takes 20 minutes. Will I be done by 09:50?",
        "We leave at 16:45. The trip takes 25 minutes. Do we ten minutes get there before 17:20?",
        "The bus gets in at 08:10. Half an hour later I walk home. Do I have until 09:15?",
        "If I have 8 crayons, might I have at least six crayons tomorrow?",
    ],
)
def test_unknown_scope_always_defers(text):
    assert analyze(text).program is None
    assert plan_reasoning(text) is None


def test_program_check_requires_all_and_only_the_bound_facts():
    facts = tuple(Quantity(Fraction(n), MINUTE) for n in (2, 4, 6))
    assert Program(facts, (0, 1, "add"), "eq", (2,)).run().verdict is True
    for program in [
        Program(facts, (0, 1, "add")),
        Program(facts, (0, 1, "add"), "lt", (0,)),
        Program(facts, (1, 2, "add"), "eq", (3,)),
        Program(facts, (0, 1, "subtract"), "eq", (-1,)),
        Program(facts, (0, 1, "execute"), "eq", (2,)),
        Program(facts, (0, 1, "multiply"), "eq", (2,)),
        Program(facts, (0, 1, "add"), "ne", (2,)),
        Program(facts, (0, 1, "elapsed"), "eq", (2,)),
        Program((facts[0], Quantity(Fraction(1), DOLLAR)), (0, 1, "add")),
    ]:
        with pytest.raises(Unsupported):
            program.run()


def test_combined_api_respects_disagreement_and_entire_turn():
    text = "My deadline is 4:20 pm. If I start at 3:50 pm and it takes 30 minutes, will I finish before the deadline?"
    plan = plan_reasoning(text)
    assert plan.action == "answer" and plan.direct_reply.startswith("No,")
    assert plan_reasoning(text, final=False) is None
    assert plan_reasoning(text, history=["Only translate."]) is None
    assert plan_reasoning(text, alternatives=[text.replace("30 minutes", "thirty minutes")]) == plan
    assert plan_reasoning(text, alternatives=[text.replace("30 minutes", "31 minutes")]).action == "clarify"
    assert plan_reasoning(text, alternatives=[text.replace("before", "by")]).action == "clarify"
    assert plan_reasoning(text, alternatives=["Forget that."]) is None
    assert plan_reasoning(text + " Just yes or no.").direct_reply == "No."
    assert plan_reasoning(text + " Just yes or no.", uncertain=True) is None
    assert plan_reasoning(text + " Tell me in Spanish.") is None
