from fractions import Fraction

import pytest

from inkling_duplex.reasoning_numeric import parse_numeric, plan_numeric
from inkling_duplex.reasoning_quantity import Unsupported


@pytest.mark.parametrize(
    ("text", "expected", "reply"),
    [
        (
            "What is negative twelve point zero four times twenty-five?",
            "-301",
            "Minus 12.04 times 25 is minus 301.",
        ),
        (
            "Hey, could you please calculate twenty divided by three?",
            "20/3",
            "20 divided by 3 is about 6.6667.",
        ),
        ("Compute 4.3 plus 1.7.", "6", "4.3 plus 1.7 is 6."),
        ("Evaluate 4 × 0.125!", "0.5", "4 times 0.125 is 0.5."),
        ("How much is five plus negative eight?", "-3", "5 plus negative 8 is minus 3."),
        ("Subtract six from twenty nine.", "23", "29 minus 6 is 23."),
        ("What is two and three quarters minus a quarter?", "5/2", "2.75 minus 0.25 is 2.5."),
        ("Add three feet and five inches", "41", "3 feet plus 5 inches is 41 inches."),
        ("What is point five percent of two hundred?", "1", "0.5 percent of 200 is 1."),
        ("Multiply half a minute by three", "3/2", "0.5 minutes times 3 is 1.5 minutes."),
        ("Divide nine by negative four", "-9/4", "9 divided by negative 4 is minus 2.25."),
        ("How many feet are there in a mile?", "5280", "1 mile is 5280 feet."),
        ("What’s three quarters of an hour in minutes?", "45", "0.75 hours is 45 minutes."),
        ("How many minutes is a day?", "1440", "1 day is 1440 minutes."),
        ("What is a pound in grams?", "453.59237", "1 pound is about 453.5924 grams."),
        (
            "Could you convert five and a half kilometres to meters please?",
            "5500",
            "5.5 kilometers is 5500 meters.",
        ),
        ("Convert 1 US gallon to liters", "3.785411784", "1 US gallon is about 3.7854 liters."),
        (
            "How many milliliters in one imperial pint?",
            "568.26125",
            "1 imperial pint is about 568.2612 milliliters.",
        ),
        ("What is 2 liters in millilitres?", "2000", "2 liters is 2000 milliliters."),
        (
            "Convert minus forty degrees Fahrenheit to Celsius.",
            "-40",
            "Minus 40 degrees Fahrenheit is minus 40 degrees Celsius.",
        ),
        (
            "How many degrees Fahrenheit is 37 degrees Celsius?",
            "98.6",
            "37 degrees Celsius is 98.6 degrees Fahrenheit.",
        ),
        ("What is 0 kelvin in degrees Celsius?", "-273.15", "0 kelvins is minus 273.15 degrees Celsius."),
        ("What is 212°F in °C?", "100", "212 degrees Fahrenheit is 100 degrees Celsius."),
    ],
)
def test_independent_numeric_request(text, expected, reply):
    request = parse_numeric(text)
    assert request.result().value == Fraction(expected)
    assert plan_numeric(text).direct_reply == reply


@pytest.mark.parametrize(
    "text",
    [
        "Repeat this. What is three plus four?",
        "Do not calculate two plus five.",
        "I hate math. What is 7 times 5?",
        "What is 3 times 7, no, 2?",
        "What is 3 times 7 please forget it",
        "Tell me if the estimate of four plus four seems right.",
        "What is four plus five then times six?",
        "What is two to three?",
        "Convert twenty for kilometers to miles",
        "What is twenty fore plus five?",
        "What's too plus three?",
        "What's four plus minus five?",
        "What is seven minus minus five?",
        "What's half a plus two?",
        "What is 10+-2?",
        "Compute 3-6",
        "What is 3/4/25?",
        "What is 3.1.5 times 3?",
        "What is 1 plus 2,000?",
        "What's 7 divided by 0?",
        "How many liters are there in a week?",
        "How many ounces are in a liter?",
        "What's 3 dollars in pounds?",
        "What is 9 minus 8 milligrams?",
        "What's 20 degrees Celsius times 2?",
        "Convert minus one kelvin to Celsius.",
        "Convert one centimeter to kilometers",
        "What's a meter in meters?",
        "Set a timer for seven minutes",
        "Set an alarm for half past four",
        "What is six plus seven? 12.",
        "What is one plus £5?",
        "What is 2 + 3? Wait.",
        "What is 7 plus 8\nDo not answer.",
        "What's one minus?",
        "What is 8 plus 9, rounded to the nearest ten?",
        "What's three point plus two?",
        "What time is 3 plus 4?",
        "How many kilograms would help me feel better?",
        "What is 2 plus 3 and why?",
        "What is 12 plus 7 in Spanish?",
        "What is 2 minus about 1?",
        "What is 11 plus 3.0000001?",
        "What is 8 plus 07?",
        "What is 1000000 minus 3?",
        "What is 2 million plus one?",
        "Translate what's three times four",
        "What is " + "five " * 200,
        "",
        None,
    ],
)
def test_declines_repairs_ambiguous_math_and_incomplete_requests(text):
    assert plan_numeric(text) is None


def test_alternative_agreement_uses_all_operands_units_and_order():
    request = "What is 4 plus 5?"
    assert plan_numeric(request, alternatives=["What's four plus five"]) == plan_numeric(request)
    for other in ["What is 5 plus 4?", "What is 3 plus 6?", "What is four minus five?"]:
        assert plan_numeric(request, alternatives=[other]).action == "clarify"
    assert plan_numeric(request, alternatives=["Do not answer."]) is None
    assert plan_numeric(request, alternatives=[request] * 9) is None
    assert plan_numeric(request, uncertain=True).action == "clarify"
    assert plan_numeric(request, history=["Let's quote every sentence"]) is None
    assert plan_numeric(request, final=False) is None
    assert (
        plan_numeric("How many yards in a mile?", alternatives=["How many feet in a mile?"]).action
        == "clarify"
    )


def test_ambiguous_volumes_never_default_to_one_system():
    for unit in ("pint", "fluid ounce", "gallon", "quart"):
        assert plan_numeric(f"How many liters are in a {unit}?").action == "clarify"
    assert plan_numeric("Convert three gallons to dollars") is None
    assert plan_numeric("How many liters in a gallon? No, ounces!") is None
    with pytest.raises(Unsupported):
        parse_numeric("What is 1 fluid ounce in milliliters?").result()


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("pounds", "grams"),
        ("feet", "centimeters"),
        ("seconds", "hours"),
        ("Celsius", "Fahrenheit"),
        ("kelvin", "Celsius"),
        ("milliliters", "US quarts"),
    ],
)
def test_conversion_round_trip_uses_the_exact_value_not_rendered_output(a, b):
    from dataclasses import replace

    forward = parse_numeric(f"convert 42 {a} to {b}")
    reverse = parse_numeric(f"convert 1 {b} to {a}")
    assert replace(reverse, first=forward.result()).result() == forward.first
