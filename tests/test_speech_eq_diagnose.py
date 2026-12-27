import numpy as np
import pytest

from scripts import speech_eq_diagnose as study


def test_calm_bias_and_true_context_interaction():
    choices = np.array([[0, 1], [1, 1], [0, 0], [0, 0]], dtype=np.int8)
    gold = np.array([[0, 1], [1, 0], [1, 0], [1, 1]], dtype=np.int8)
    x = np.stack([choices] * 3)
    scored = study.analyze(gold, {"calm": x, "solved": np.stack([gold] * 3)}, "calm")
    assert scored["all"]["calm"]["turn_accuracy"] == 0.5
    assert scored["balanced"]["calm"]["turn_accuracy"] == 0.5
    assert scored["balanced"]["solved"]["turn_accuracy"] == 1.0
    assert scored["opposite"]["solved"]["turn_accuracy"] == 1.0
    assert scored["two_mismatches"]["solved"]["n"] == 1
    assert scored["two_mismatches"]["calm"]["both_accuracy"] == 0.0
    assert scored["zero_mismatches"]["calm"]["both_accuracy"] == 1.0


def test_half_credit_for_order_ties_and_no_spurious_empty_groups():
    gold = np.zeros((5, 2), np.int8)
    variants = np.stack([gold, 1 - gold, 1 - gold])
    results = study.analyze(gold, {"longer": variants}, "longer")
    assert results["all"]["longer"]["turn_accuracy"] == pytest.approx(1 / 3)
    assert results["opposite"]["longer"] is None
    assert results["balanced"]["longer"] is None
    assert results["unstable"] == 10


def test_fixed_input_length_and_lock_required():
    with pytest.raises(ValueError):
        study.analyze(np.zeros((4, 1), np.int8), {}, "calm")
