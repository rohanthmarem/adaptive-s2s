import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from benchmark_reasoning_confusions import Direct, auc, outcome, split
from reasoning_confusions import (
    Channel,
    alignment,
    faults,
    gated,
    retention_threshold,
    tokens,
)

from inkling_duplex.reasoning_numeric import plan_numeric


@pytest.mark.parametrize(
    ("reference", "heard", "bad", "gaps"),
    [
        ("one plus six", "one plus six", set(), set()),
        ("six minus one", "six plus one", {1}, set()),
        ("minus six plus one", "six plus one", set(), {0}),
        ("six plus one", "sixty plus one", {0}, set()),
        ("one point three", "one three", set(), {1}),
        ("one plus six", "one plus six hundred", {3}, set()),
        ("one hundred and two", "one hundred two", set(), set()),
        ("seven feet in inches", "seven feet in", set(), {3}),
        ("convert three miles", "convert three smiles", set(), {2}),
        ("one two", "", set(), {0}),
    ],
)
def test_word_alignment_preserves_deletions_insertions_and_substitutions(reference, heard, bad, gaps):
    a, b = tokens(reference), tokens(heard)
    paired = alignment(a, b)
    assert tuple(x for x, _ in paired if x is not None) == a
    assert tuple(x for _, x in paired if x is not None) == b
    assert faults(a, b) == (bad, gaps)


def test_exact_identity_is_not_used_to_rewrite_a_number():
    examples = [("what is thirty plus one", "what is thirteen plus one")] * 50 + [
        ("what is nine plus one", "what is nine plus one")
    ] * 50
    model = Channel.train(examples, 20)
    risk = model.risk("what is thirteen plus one")
    good = model.risk("what is nine plus one")
    assert risk > good
    for text in (
        "what is thirteen plus one",
        "what is nine plus one",
        "Do not answer. What is nine plus one?",
    ):
        original = plan_numeric(text)
        assert gated(model, 1, text) == original
        result = gated(model, good, text)
        assert result == original or result.action == "clarify"
    assert gated(model, good, "what is thirteen plus one").action == "clarify"
    assert gated(model, good, "what is nine plus one", final=False) is None


def test_threshold_preserves_ties_and_rejects_empty_calibration():
    assert retention_threshold([0.9, 0.2, 0.8, 0.3], 0.75) == 0.8
    assert retention_threshold([0.1, 0.1, 0.1, 0.2], 0.5) == 0.1
    with pytest.raises(ValueError):
        retention_threshold([], 0.75)


def test_splits_hold_out_speakers_and_remove_duplicate_prompt_text_from_other_folds():
    speakers = {str(i): i for i in range(10)}
    rows = [{"speakerId": name, "transcription": f"question {name}"} for name in speakers]
    rows.append({"speakerId": "2", "transcription": "QUESTION 0"})
    train, cal, test = split(rows, speakers, 0)
    assert len(train) == 6 and len(cal) == len(test) == 2
    assert not any(x["transcription"].lower() == "question 0" for x in train + cal)


def test_detection_is_compared_within_fold_with_half_credit_for_ties():
    rows = [
        Direct(i, i // 2, i % 2 == 0, True, {"context": score}, {}, False)
        for i, score in enumerate((0.1, 0.5, 0.5, 0.5))
    ]
    assert auc(rows, "context") == {"pairs": 2, "weighted_auc": 0.75}
    summary = outcome(rows, lambda r: r.correct)
    assert summary["flagged_errors"] == 2
    assert summary["correct_replies_lost"] == 0
    assert summary["expected_wrong_if_random_same_size_by_fold"] == 1
