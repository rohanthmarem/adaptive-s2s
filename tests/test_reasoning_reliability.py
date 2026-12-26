import sys
from fractions import Fraction
from pathlib import Path

import pytest

from inkling_duplex.reasoning_evidence import Equation, Proposal
from inkling_duplex.reasoning_quantity import Unsupported
from inkling_duplex.reasoning_reliability import evidence, inspect_evidence, scope
from inkling_duplex.reasoning_tree import parse_story

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from fit_reasoning_reliability import calibrate, top_budget

STATEMENT = "I bought 38 oranges and 7 bananas. My friend bought 4 oranges."
QUESTION = STATEMENT + " How many oranges did we buy together?"
Y = Proposal(Equation((0, 2), ("+", 0, 1)), Fraction(42), (1,), 3.1, 0.96, 0.91, 0)


@pytest.mark.parametrize("mode", ["calibrate", "grounding", "joint", "structure", "compact"])
def test_reliability_uses_neither_problem_values_nor_computed_answer(mode):
    from dataclasses import replace

    p = parse_story(QUESTION)
    q = parse_story(QUESTION.replace("38", "eight").replace("7", "3").replace("4", "twenty"))
    assert p.values != q.values
    assert evidence(p, Y, mode) == evidence(q, replace(Y, value=Fraction(-100)), mode)


@pytest.mark.parametrize(
    "text",
    [
        "Please quote this to my daughter. " + QUESTION,
        "Can you store the following question for me " + QUESTION,
        "Do not calculate. " + QUESTION,
        "I need help. " + QUESTION,
        "Repeat after me, " + QUESTION,
        "I was really upset. " + QUESTION,
        STATEMENT,
        QUESTION + " I meant three.",
        QUESTION + " Please repeat.",
        QUESTION + " No wait.",
        QUESTION.replace("oranges", "oranges?"),
        QUESTION.replace("38", "about 38"),
        QUESTION.replace("7", "7%"),
    ],
)
def test_non_answers_are_screened_before_arithmetic(text):
    with pytest.raises(Unsupported):
        scope(text, parse_story(text))
    assert inspect_evidence(text) is None


def test_scope_accepts_an_unpunctuated_math_narrative_but_rejects_dubious_turns():
    unpunctuated = QUESTION.lower().replace(".", "").replace("?", "")
    scope(unpunctuated, parse_story(unpunctuated))
    for kwargs in (
        {"alternatives": ["something else"]},
        {"alternatives": [QUESTION] * 9},
        {"history": ["remind me"]},
        {"final": False},
        {"uncertain": True},
    ):
        assert inspect_evidence(QUESTION, **kwargs) is None


def test_coverage_at_a_tie_is_order_independent():
    fixed = [(0.97, True, Y)]
    ties = [(0.94, True, Y), (0.94, True, Y), (0.94, False, Y), (0.94, False, Y)]
    assert top_budget(fixed + ties, 2) == top_budget(fixed + ties[::-1], 2)
    assert top_budget(fixed + ties, 2)["correct"] == 1.5
    assert top_budget(fixed + ties, 2)["returned"] == 2
    assert top_budget(fixed + ties, 3)["partial_correct"] == 2


def test_strict_gate_excludes_all_tied_with_the_largest_error_and_disables_small_samples():
    high = [(0.99, True, Y)] * 10
    tied = [(0.98, True, Y), (0.98, False, Y)]
    result = calibrate(high + tied)
    assert result["threshold"] == 0.98 and result["eligible"]["returned"] == 10
    assert calibrate(high[:-1] + tied)["threshold"] == 1
    assert calibrate([(0.5, True, Y)] * 10)["threshold"] == 1
