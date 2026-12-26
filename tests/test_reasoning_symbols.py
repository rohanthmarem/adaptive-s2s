import pytest

from inkling_duplex.reasoning import plan_reasoning
from inkling_duplex.reasoning_learned import plan_reasoning as plan_learned
from inkling_duplex.reasoning_numeric import plan_numeric


@pytest.mark.parametrize("planner", [plan_reasoning, plan_learned, plan_numeric])
@pytest.mark.parametrize(
    "text",
    [
        "Convert 2 Mm to meters",
        "What is 1ML in liters?",
        "Is 1 Mm more than 5 meters?",
        "Would 1 ML be greater than 3 liters?",
        "How many seconds are in 1 Ms?",
        "How many grams in 1 Mg?",
        "Convert 1 liter to ML",
        "Convert 1 kg to G",
        "Convert 1 gram to KG",
        "What is 1 centiliter in CL?",
        "Convert 1 liter to DL",
        "Is 1MM greater than 2 mm?",
        "Is 1 KM longer than 10 meters?",
        "Calculate 2 + 3!",
        "What is 2 times 5!",
        None,
    ],
)
def test_unsupported_symbols_do_not_fall_through_to_another_interpretation(planner, text):
    assert planner(text) is None


@pytest.mark.parametrize("planner", [plan_reasoning, plan_learned, plan_numeric])
@pytest.mark.parametrize(
    ("source", "target", "expected"),
    [
        ("2 mL", "liters", "0.002 liters."),
        ("2ml", "L", "0.002 liters."),
        ("2 mm", "meters", "0.002 meters."),
        ("2 kg", "g", "2000 grams."),
        ("2 KILOMETERS", "METERS", "2000 meters."),
    ],
)
def test_admitted_symbols_and_spelled_units_are_preserved(planner, source, target, expected):
    reply = planner(f"Convert {source} to {target}")
    assert reply and reply.action == "answer"
    assert reply.direct_reply.endswith(expected)


@pytest.mark.parametrize("planner", [plan_reasoning, plan_learned, plan_numeric])
def test_punctuation_and_alternatives_do_not_erase_unit_conflicts(planner):
    heard = "Convert 1 mL to liters."
    assert planner(heard, alternatives=["Convert 1 ML to liters."]) is None
    assert planner(heard, alternatives=["Convert 1 ml to liters."]) == planner(heard)
