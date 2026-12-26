import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from benchmark_reasoning_evidence import ARMS, correct, exposure, linked, score
from benchmark_reasoning_tree import Overlap
from reasoning_evidence_holds import Example, annotated, number

from inkling_duplex.reasoning_reliability import inspect_evidence
from inkling_duplex.reasoning_tree import parse_story


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (" 0 ", 0),
        ("7,931", 7931),
        ("2,3", None),
        ("1/2", Fraction(1, 2)),
        ("1/0", None),
        ("1; 2", None),
        ("15 or 25", None),
        ("23 feet", None),
        ("3e+001", None),
    ],
)
def test_public_reference_requires_a_single_explicit_scalar(raw, expected):
    assert number(raw) == expected


def test_unsolvable_and_rejected_answer_keys_have_separate_denominators():
    fields = {"solvability": "1", "accuracy": "1.0", "model": "m", "question": "q", "answer": "0"}
    good = annotated(1, fields)
    bad = annotated(2, dict(fields, accuracy="0.0"))
    unsolvable = annotated(3, dict(fields, solvability="0"))
    assert correct(good, Fraction(0))
    assert not correct(unsolvable, None)
    stats = Counter()
    for r in (good, bad, unsolvable):
        score(stats, r, Fraction(0))
    assert stats["answerable"] == stats["unscored"] == stats["unsolvable"] == 1
    assert stats["correct"] == stats["false_proposals"] == stats["unscored_proposals"] == 1


def test_counterfactual_score_requires_both_correct_source_and_rejected_edit():
    examples = [
        Example(8, "first", "s", "numeric", Fraction(0)),
        Example(42, "second", "s", "unsolvable", original=8, cause=2),
    ]
    overlap = {8: "different", 42: "different"}
    for a, b, passing in [
        (Fraction(0), None, 1),
        (Fraction(2), None, 0),
        (Fraction(0), Fraction(0), 0),
        (None, None, 0),
    ]:
        outcomes = {8: dict.fromkeys(ARMS, a), 42: dict.fromkeys(ARMS, b)}
        report = linked(examples, outcomes, overlap)
        assert report["all"]["verified"]["original_correct_edit_rejected"] == passing


def test_overlap_screen_excludes_dataset_preview_and_numeric_variants():
    text = "Mara has 3 apples and 4 plums. How many pieces of fruit does she have?"
    r = Example(0, text, "m", "numeric", Fraction(7))
    p = parse_story(text)
    assert exposure(Overlap([]), "mathwell", r, p) == "dataset_preview"
    assert exposure(Overlap([text]), "umwp", r, p) == "exact"
    assert exposure(Overlap([text.replace("3", "nine")]), "umwp", r, p) == "same_template"


def test_offline_review_never_speaks_or_overrides_words():
    text = "Mara has 12 cards. Yen has 4 cards. How many cards do they have together?"
    result = inspect_evidence(text)
    assert result and not hasattr(result, "direct_reply")
    p = parse_story(text)
    assert result.proposal.value == result.proposal.equation.evaluate(p.values) == 16
    assert result.proposal.omitted == ()
    assert inspect_evidence(text, alternatives=[text.replace("12", "20")]) is None
