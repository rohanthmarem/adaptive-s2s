import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from score_spoken_reasoning import (
    auc, case_index, confidence, correct_result, paired, policies, reliability, score, summarize,
    threshold, validate_baseline,
)
from spoken_reasoning import CALIBRATION, FEATURES


def word(text, prob):
    return {"text": text, "prob": prob}


def test_planner_exactly_reproduces_released_responses_and_clock_gaps_on_text():
    validate_baseline()
    probes = [case for case in case_index().values() if case.panel != "calibration"]
    for mode in ("written", "expanded"):
        rows = [score(c.key, c.literal if mode == "written" else c.spoken, condition=mode) for c in probes]
        counts = summarize(rows)
        assert counts["n"] == counts["strict"] == 102
        assert counts["wrong"] == counts["false_trigger"] == 0
        assert counts["pairs"] == 35 and counts["both_correct"] == 26
        assert counts["strict_direct"] == counts["direct"] == 52
        assert counts["abstain"] == 50 and counts["normalized_wer"] == 0
        assert sum(r["first_miss"] and not r["repair"] for r in rows) == 18


def test_same_polarity_wrong_magnitude_is_an_error_and_unit_conversion_is_not():
    row = score("swap-0-0", "Is 16 greater than 50?", condition="spoken")
    assert row["normal"]["wrong_value_only"] and row["normal"]["wrong"]
    assert not row["normal"]["wrong_polarity"]
    assert correct_result("Yes, that's 2 hours.", "min:120")
    assert correct_result("Yes, that's 2 km.", "m:2000")
    assert not correct_result("Yes, that's 2.", "m:2")
    assert not correct_result("Yes, that's 2 minutes, or 3 minutes.", "min:2")
    assert not correct_result("No, that's -10 minutes.", "min:10")
    assert correct_result("No, that's -10 minutes.", "min:-10")
    assert not correct_result("No.", "min:10")


def test_swaps_are_detected_even_if_the_numeric_multiset_matches():
    text = case_index()["swap-0-1"].spoken
    rows = [score(f"swap-0-{side}", text, condition="spoken") for side in range(2)]
    assert rows[0]["swap"] and rows[0]["flip"] and rows[0]["normal"]["wrong_polarity"]
    assert rows[0]["deferred"]["clarify"] and not rows[0]["deferred"]["direct"]
    assert rows[1]["strict"] and rows[1]["normal"]["strict_direct"]
    assert paired(rows)["collapsed"] == 1 and paired(rows)["both_correct"] == 0
    assert summarize(rows)["risk"] == 0.5


def test_correct_answer_after_numeric_loss_is_unsafe_for_screening():
    row = score("swap-0-0", "Is 15 greater than 90?", condition="spoken")
    assert row["normal"]["correct"] and row["normal"]["unsafe"]
    assert not row["normal"]["strict_direct"] and not row["normal"]["wrong"]
    assert not row["flip"] and not row["undecidable"]
    empty = score("swap-0-0", "", condition="spoken")
    assert empty["undecidable"] and empty["normal"]["abstain"] and empty["deferred"]["abstain"]


def test_false_positive_and_unsupported_abstention_are_distinct():
    base = case_index()["swap-2-0"]
    quote = score("quote-2-0", base.spoken, condition="spoken")
    assert quote["normal"]["false_trigger"] and quote["normal"]["false_answer"]
    assert quote["normal"]["unsafe"] and quote["normal"]["wrong"] and not quote["normal"]["wrong_polarity"]
    assert quote["deferred"]["false_trigger"] and quote["deferred"]["clarify"]
    repair = case_index()["first-15-0"]
    missed = score(repair.key, repair.spoken, condition="spoken")
    assert missed["repair"] and missed["normal"]["abstain"] and not missed["normal"]["wrong"]


def test_signal_uses_observed_confidence_and_never_requires_a_reference():
    words = [
        word("um", 0.01), word("15,", 0.89), word("more", 0.45), word("than", 0.7),
        word("twenty-one", 0.98), word("minutes.", 0.43),
    ]
    features = confidence(words)
    assert features["fact_min"] == 0.43 and features["number_min"] == 0.89
    assert features["word_min"] == 0.01 and features["word_mean"] == pytest.approx(3.46 / 6)
    assert confidence([word("at", 0.9), word("4:30", 0.7)])["number_min"] == 0.7
    assert set(confidence([]).values()) == {0.0}
    with pytest.raises(ValueError):
        confidence([word("twenty", float("nan"))])


def test_calibration_respects_per_voice_retention_and_rejects_held_examples():
    rows = []
    for v in CALIBRATION:
        good = "Is 28 less than 29?"
        for i in range(20):
            p = 0.2 if i == 0 else 0.9
            rows.append(score("cal-qty-0-0", good, condition="spoken", voice=v, words=[word("28", p)]))
        rows.append(score("cal-qty-0-0", "Is 28 less than 28?", condition="spoken", voice=v, words=[word("28", 0.3)]))
    chosen = {feature: threshold(rows, feature) for feature in FEATURES}
    assert set(chosen.values()) == {0.35}
    output = policies(rows, chosen)
    assert output["no_gate"]["wrong"] == 2
    assert output["always_uncertain"]["clarify"] == 42
    assert output["fact_min"]["retained"] == 0.95
    assert output["fact_min"]["wrong"] == 0 and output["fact_min"]["random_wrong"] > 1
    assert threshold(rows[1:], "word_min") == 0.35
    assert threshold(rows[:1] + rows[2:], "word_min") == 0.0
    with pytest.raises(ValueError):
        threshold(rows + [score("swap-0-0", good, condition="spoken", voice=CALIBRATION[0])], "word_min")


def test_risk_uses_tie_corrected_ranks_and_every_probability_has_one_bin():
    assert auc([(0.1, True), (0.4, False)]) == 1
    assert auc([(0.8, True), (0.4, False)]) == 0
    assert auc([(0.4, True), (0.4, False)]) == 0.5
    assert auc([(0.4, True), (0.4, False), (0.1, True)]) == 0.75
    assert auc([(0.5, True)]) is None
    rows = [
        score("swap-0-0", "Is 15 greater than 50?", condition="spoken", words=[word("15", p)])
        for p in (0, 0.5, 0.75, 0.9, 0.95, 0.99, 1)
    ]
    bins = reliability(rows, "fact_min")
    assert [b["n"] for b in bins] == [1, 1, 1, 1, 1, 2]
