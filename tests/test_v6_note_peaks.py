import numpy as np
import pytest

from scripts.v6_note_peaks import choices, stats


def test_segmentation_and_candidates_do_not_depend_on_the_annotation():
    words = [
        {"text": text, "start": a, "end": a + 0.2, "focus_id": code}
        for text, a, code in zip(
            ["one", "two", "three", "four"],
            [0.0, 0.4, 3.0, 3.5],
            [160, 20, 30, 150],
            strict=True,
        )
    ]
    trace = {
        "audio_ms": 4000,
        "delay_ms": 160,
        "words": words,
        "focus": {"available_ms": 4000},
    }
    controls = {"timing": [50, 70, 250, 60], "expresso": [50, 60, 11, 12]}
    result = choices(trace, 50, controls)
    assert [r["listeners"] for r in result] == [0, 3]
    assert [r["timing"] for r in result] == [1, 2]
    assert [r["rotated"] for r in result] == [1, 2]
    assert [r["gap"] for r in result] == [140, 120]
    with pytest.raises(ValueError):
        choices(trace, 50, {"expresso": [20, 50]})


def test_partial_coverage_and_empty_signals_keep_the_same_denominators():
    row = {
        "listeners": 1,
        "timing": 0,
        "duration": 0,
        "expresso": 1,
        "rotated": 0,
        "gap": 70,
        "members": (0, 1),
    }
    data = {
        "a": ([row], np.array([0, 1]), np.array([True, True])),
        "b": ([row], np.array([0, 0]), np.array([False, False])),
    }
    result = stats(data)
    assert result["calls"] == 2
    assert result["unmarked"] == 1
    assert result["outside"] == 1
    assert result["models"]["listeners"]["rate"] == 0.5
    assert result["models"]["listeners"]["delta_timing"] == 0.5
    assert stats({"a": ([], np.array([]), np.array([]))})["calls"] == 0
