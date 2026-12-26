import sys
from fractions import Fraction
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from benchmark_reasoning_expression import (
    BASE,
    UNION,
    Prediction,
    arm_counts,
    grade,
    interventions,
    paired,
)
from reasoning_expression_holds import labeled, masked
from reasoning_numeric_references import Trial

from inkling_duplex.reasoning import ReasoningPlan


def test_masking_removes_number_identity_but_preserves_questions():
    assert masked("What's fifty one plus 3?") == masked("What’s 71 plus one hundred?")
    assert masked("What is 9 divided by 7?") != masked("What is 9 multiplied by 7?")
    assert masked("Convert 0.1 kg to grams") != masked("Convert 0.1 kg to pounds")


def test_public_alignment_is_by_source_row_not_order_of_selected_questions():
    examples = [("other", "weather"), ("ask", "qa_maths")]
    items = list(labeled(examples, "slurp", "test", {"1": ["root", "16", ""]}))
    assert [v.kind for v in items] == ["control", "root"]
    assert items[1].gold == Fraction(4)
    with pytest.raises(KeyError):
        list(labeled(examples, "slurp", "test", {"0": ["number", "7", ""]}))
    with pytest.raises(ValueError):
        list(labeled(examples, "slurp", "test", {"0": ["unknown"], "1": ["root", "16", ""]}))


def test_grader_checks_last_step_units_and_answer_eligibility():
    t = Trial(4, "", "calculator", "number", Fraction(12), "inch")
    plan = ReasoningPlan("answer", "3 plus 1 is 4. 4 times 3 inches is 12 inches.", "length")
    assert grade(t, plan) == "correct"
    assert grade(t, ReasoningPlan("answer", "12 inches is 1 foot.", "length")) == "wrong_output"
    assert grade(Trial(4, "", "calculator", "missing"), plan) == "unsupported_answer"
    assert grade(Trial(4, "", "oos", "control"), plan) == "control_answer"
    assert grade(t, None) == "deferred"


def test_cluster_weighting_preserves_multiple_repeats_and_deferrals():
    t = Trial(1, "", "calculator", "number", Fraction(2))
    example = Prediction("slurp", t, "one", {BASE: "deferred", UNION: "correct"})
    other = Prediction("slurp", t, "two", {BASE: "correct", UNION: "correct"})
    out = paired([example, example, example, other])
    assert out["masked_forms"] == 2
    assert out["macro_accuracy_pct"] == {"base": 50, "union": 100}
    assert out["pooled_delta_pp"] == 75
    assert arm_counts([example, other])[UNION]["answered"] == 2


def test_structural_pairs_change_operands_or_preserve_scalar_by_construction():
    pairs = list(interventions(rounds=10))
    assert len(pairs) == 40 and pairs == list(interventions(rounds=10))
    for kind, ((left, a), (right, b)) in pairs:
        assert left != right
        assert (a == b) == (kind == "same_output")
