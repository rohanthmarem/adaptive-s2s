import sys
from fractions import Fraction
from pathlib import Path

import pytest

from inkling_duplex.reasoning_evidence import Equation, inventory, rank, vectors
from inkling_duplex.reasoning_quantity import Unsupported
from inkling_duplex.reasoning_tree import parse_story

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from reasoning_evidence_data import Record, align, partition


def test_each_executable_program_has_its_own_code():
    for n, expected in [(2, 6), (3, 86), (4, 1568)]:
        options = inventory(n)
        assert len({eq for eq, _ in options}) == len({code for _, code in options}) == expected
        for eq, code in options:
            assert len(code) == n * (n - 1) // 2
            assert not set(eq.indices) & set(eq.unused(n))


def test_partial_programs_report_unused_facts_and_preserve_operand_direction():
    p = parse_story("I need 10 bags. My cousin needs 4 hats. I have 3 bags. How many more bags do I need?")
    goal = Equation((0, 2), ("-", 0, 1))
    gold = goal.edges(3)
    assert gold == ("only_left", "-", "only_right")
    tags = {op for _, code in inventory(3) for op in code}
    scores = [{key: 9.0 if key == target else 0.0 for key in tags} for target in gold]
    best = rank(p, scores)
    assert best.omitted == (1,)
    assert best.equation == goal and best.value == 7
    assert rank(p, scores, complete=True).omitted == ()
    assert Equation((0, 2), ("-", 1, 0)).evaluate(p.values) == -7


@pytest.mark.parametrize("indices", [(0, 0), (1, 0), (-1, 0), (0, 3), (0,)])
def test_inputs_are_ordered_distinct_and_grounded(indices):
    with pytest.raises(Unsupported):
        Equation(indices, ("+", 0, 1)).evaluate((1, 2, 3))


def test_gold_equation_is_only_a_label_if_uniquely_supported():
    t = "Lia has 8 hats. Jan has 4 coats. Lia gets 7 hats. How many hats does Lia have?"
    r = Record(t, Fraction(15), "7 + 8")
    assert align(r, parse_story(t)) == Equation((0, 2), ("+", 0, 1))
    assert align(r, parse_story(t.replace("4 coats", "7 coats"))) is None
    assert align(Record(t, Fraction(12), "7+8"), parse_story(t)) is None
    assert align(Record(t, Fraction(15), "7+9-1"), parse_story(t)) is None


def test_masking_keeps_features_and_splits_independent_of_numeric_values():
    t = "Mari has 7 tools and her brother has 8 notebooks. Mari found 3 tools. How many tools does she have now?"
    p = parse_story(t)
    q = parse_story(t.replace("7", "nineteen").replace("8", "2").replace("3", "53"))
    assert p.values != q.values and partition(p) == partition(q)
    for mode in ("bag", "blind", "factors", "relations"):
        assert vectors(p, mode) == vectors(q, mode)


def test_zero_denominator_does_not_trigger_a_lower_ranked_equation():
    p = parse_story("I have 3 cards and 0 friends. How many cards go to each friend?")
    scores = [{code[0]: float(code[0] == "/") for _, code in inventory(2)}]
    with pytest.raises(Unsupported):
        rank(p, scores)
