import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from benchmark_reasoning_tree import (
    EXPERIMENT,
    FIT,
    MODEL,
    Overlap,
    Record,
    check_formula,
    digest,
    final_number,
    parse_story,
    reask,
    renumber,
)

BODY = "Mara has 12 red apples. Rob has 4 red apples. "
TOTAL = BODY + "How many apples do they have together?"
DELTA = BODY + "How many more red apples does Mara have than Rob?"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("It is 2 + 3.\n#### 5", 5), ("#### 1,009", 1009), ("10.25", Fraction(41, 4)), ("unscored", None)],
)
def test_reference_answers_use_the_marked_final_value(raw, expected):
    assert final_number(raw) == expected


def test_train_overlap_includes_numeric_variants_and_near_duplicates():
    index = Overlap([TOTAL])
    variant = TOTAL.replace("12", "6").replace("4", "eight")
    assert index.kind(variant, parse_story(variant)) == "same_template"
    longer = "I have a question. " + TOTAL
    assert index.kind(longer, parse_story(longer)) == "overlap"
    fresh = "Three packs hold 17 markers each. How many markers are there?"
    assert index.kind(fresh, parse_story(fresh)) == "different"


def test_gold_formulas_are_checked_but_never_sent_to_the_predictor():
    p = parse_story(TOTAL)
    assert check_formula(Record(TOTAL, Fraction(16), "12+4"), p) == ("+", 0, 1)
    assert check_formula(Record(TOTAL, Fraction(8), "12+4"), p) is None
    assert check_formula(Record(TOTAL, Fraction(8), "10-2"), p) is None
    fresh = renumber(p)
    assert p.tokens == fresh.tokens and p.values != fresh.values


def test_contrast_changes_only_the_question():
    records = [Record(TOTAL, Fraction(16), "12+4"), Record(DELTA, Fraction(8), "12-4")]
    result = reask(records)
    assert result["blind"]["pairs"] == 1
    assert result["blind"]["changed_answer"] == 0
    assert result["blind"]["both_correct"] == 0


def test_public_results_distinguish_prior_exposure_from_training():
    report = json.loads((EXPERIMENT / "tree_external.json").read_text())
    assert report["model"] == digest(MODEL) == json.loads(FIT.read_text())["model"]
    assert report["reference_audit"]["identical_gsm8k_question_and_solution"] == 1319
    assert report["tests"]["gsm8k"]["prior_exposure"]["exact"] == 1319
    cog = report["tests"]["cogcomp"]
    for counts in cog["arms"].values():
        assert counts["all"]["n"] == 1492
        assert counts["no_prior_match"]["n"] == cog["prior_exposure"]["different"]
        assert counts["no_prior_match"]["n"] < counts["different"]["n"]
