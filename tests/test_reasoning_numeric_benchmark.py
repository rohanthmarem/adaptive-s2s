import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from benchmark_reasoning_numeric import (
    evaluation_path,
    grade,
    matches,
    run_arm,
    signature,
)
from reasoning_numeric_references import (
    Trial,
    counterfactuals,
    labeled_question,
    temperature,
)


@pytest.mark.parametrize("name", ["numeric", "confusion"])
def test_replays_do_not_replace_the_original_measurements(name):
    frozen = evaluation_path(name, False, None)
    assert evaluation_path(name, True, None) != frozen
    with pytest.raises(ValueError, match="overwrite"):
        evaluation_path(name, True, frozen)


@pytest.mark.parametrize(
    ("value", "unit", "reply", "ok"),
    [
        (4, "", "2 plus 2 is 4.", True),
        (4, "", "That's 4 feet.", False),
        (4, "foot", "That's 4 feet.", True),
        (4, "foot", "That's 4 inches.", False),
        (4, "foot", "That's 4.", False),
        (Fraction("1/3"), "", "1 divided by 3 is 0.3333.", False),
        (Fraction("1/3"), "", "1 divided by 3 is about 0.3333.", True),
        (Fraction("1/3"), "", "1 divided by 3 is about 0.333.", False),
        (Fraction("1/30000"), "", "1 divided by 30000 is about 0.", False),
        (-40, "Celsius", "Minus 40 degrees Fahrenheit is minus 40 degrees Celsius.", True),
        (-40, "Celsius", "Minus 40 degrees Fahrenheit is minus 40 degrees Fahrenheit.", False),
        (0, "Kelvin", "Minus 273.15 degrees Celsius is 0 kelvins.", True),
        (None, "", "That's 0.", False),
    ],
)
def test_scorer_reads_only_the_answer_with_exact_units(value, unit, reply, ok):
    assert matches(value, unit, reply) == ok


def test_same_output_from_different_inputs_fails_exact_slot_match():
    trial = Trial(
        7,
        "What is 1 plus 9?",
        "SimpleMath",
        "arithmetic",
        Fraction(10),
        slots=("plus", Fraction(5), Fraction(5)),
    )
    for name in ("numeric", "frozen", "frozen_then_numeric"):
        assert grade(trial, *run_arm(name, trial.text)) == "lucky_scalar"
        changed = replace(trial, text="What is five plus five?")
        assert grade(changed, *run_arm(name, changed.text)) == "correct"


def test_check_equivalent_question_forms_without_requiring_identical_audio():
    assert signature("frozen", "compute two plus three") == ("plus", Fraction(2), Fraction(3))
    assert signature("frozen", "compute two plus three") == signature("frozen", "what's 2 plus 3")
    assert run_arm("numeric_exact", "What is one divided by three?")[1] is None
    assert run_arm("numeric_exact", "What is one divided by four?")[1] is not None
    assert signature("numeric", "calculate twenty minus nine") == signature("numeric", "what is 20 minus 9?")
    assert signature("numeric", "calculate twenty minus nine") != signature(
        "numeric", "calculate nine minus twenty"
    )


def test_reference_temperature_formula_is_independently_anchored_at_absolute_zero():
    assert temperature(Fraction(32), "Fahrenheit", "Celsius") == 0
    assert temperature(Fraction("273.15"), "Kelvin", "Fahrenheit") == 32
    assert temperature(Fraction(-1), "Kelvin", "Celsius") is None


def test_metric_volumes_do_not_require_a_customary_system():
    slots = {"unit1": "liter", "unit2": "milliliter", "amount": 7}

    def reference(a):
        return labeled_question(0, "", {"intent": "UnitConversion", "slots": a}).gold

    assert reference(slots) == 7000
    assert reference(dict(slots, unit2="liter", unit1="milliliter")) == Fraction(7, 1000)
    assert reference(dict(slots, unit1="quart")) is None


def test_counterfactuals_change_once_and_recompute_all_slots():
    trial = labeled_question(
        1,
        "what is 6 divided by 3",
        {"intent": "SimpleMath", "slots": {"op": " divided by ", "number1": 6, "number2": 3}},
    )
    flip, swap = counterfactuals([trial])
    assert flip[2].gold == 18 and flip[2].slots == ("times", 6, 3)
    assert swap[2].gold == Fraction(1, 2) and swap[2].slots == ("divided by", 3, 6)
    length = labeled_question(
        1,
        "how many inches are in 2 yards",
        {"intent": "UnitConversion", "slots": {"unit1": "yard", "unit2": "inch", "amount": 2}},
    )
    [(name, old, new)] = counterfactuals([length])
    assert name == "target"
    assert old.gold == 72
    assert new.gold != old.gold
    assert old.slots[:3] == new.slots[:3]
