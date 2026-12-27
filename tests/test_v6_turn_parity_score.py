import numpy as np
import pytest

from scripts import v6_prosem as ps
from scripts import v6_prosem_metrics as metrics
from scripts import v6_turn_parity_score as report


def test_clustered_intervals_aggregate_across_readers():
    rows = ["a", "a", "a", "b"] * 2
    first = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    assert report.interval(rows, first)["ci95"] == [0.5, 0.5]
    assert report.interval(rows, first)["clusters"] == 2
    skew = report.interval(rows, [1, 1, 1, 0] * 2)
    assert skew["estimate"] == 0.75 and skew["ci95"] == [0.0, 1.0]
    for bad in ([], [1] * 7, [np.nan] * 8):
        with pytest.raises(ValueError):
            report.interval(rows, bad)


def test_native_invalid_letters_and_exchange_remain_in_denominator():
    panel = metrics.Panel(
        np.array([0, 1, 2, 3]), np.array([0, 0, 1, 1]), np.array([1, 1, 3, 3]), np.full(4, 8)
    )
    labels = np.array([[0, 1], [1, 0], [2, 2], [3, 3]])
    native = np.array(report.qd.CFG["choices"])[labels]
    native[2, 0] = 123
    data = {"native": native, "scores": np.eye(7)[labels]}
    result = report.intent(panel, data)
    assert result["by_arm"]["offline"]["both"] == 1
    assert result["by_arm"]["offline"]["format"] == 3
    assert result["by_arm"]["stream"]["exchange"] == 1
    assert result["agreement"].tolist() == [False, False, False, True]
    assert result["quality_delta"].tolist() == [-1.0, 1.0]


def test_translation_uses_strict_both_directions_and_all_tokens():
    rows = [
        ps.Example(1, "act", "one", 0, "Can I wait?"),
        ps.Example(2, "act", "one", 1, "Wait for me."),
    ]

    class Tokenizer:
        def decode(self, seq, **kwargs):
            return {1: "Can I wait?", 2: "Wait for me."}[seq[0]]

    values = np.array([[[1, 7], [1, 8]], [[2, 7], [1, 7]]])
    result = report.translation(
        rows, {"generated": values, "lengths": np.full((2, 2), 2)}, Tokenizer(), [7, 8]
    )
    assert result["by_arm"]["offline"]["both"] == 1
    assert result["by_arm"]["stream"]["both"] == 0
    assert result["by_arm"]["offline"]["own_chrf"] == 1.0
    assert not result["agreement"].any()
    assert result["quality_delta"].tolist() == [-1.0]
    assert result["pair_predicate"] == ["act"]


def test_reused_packets_must_agree_and_changed_packets_can_still_agree():
    same = np.array([True, False, False])
    ok = np.array([True, True, False])
    assert report.retention(same, ok) == {"same": 1, "different": 2, "same_decision_if_changed": 1}
    with pytest.raises(ValueError):
        report.retention(same, ~ok)
