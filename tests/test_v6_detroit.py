import numpy as np
import pytest

from scripts import v6_detroit as data


def line(start, end, words, person="A"):
    return {
        "StTime": str(start),
        "EnTime": str(end),
        "Content": words,
        "Spkr": person,
    }


def test_human_lines_require_standalone_filled_pauses_and_keep_normal_answers():
    assert data.targets("Uh, I actually do.") == (1, 0)
    assert data.targets("<laugh > um...") == (1, 1)
    assert data.targets("<LAUGH>") == (0, 1)
    assert data.targets("Uh-huh. Nuh-uh. Uh-uh. Um-") == (0, 0)
    assert data.targets("I can hum, uh...") == (1, 0)
    assert data.targets("Hum, summary.") == (0, 0)
    for bad in ("(pause 0.2)", "[Um]", "these /words/", "<ts>", ""):
        assert data.targets(bad) is None


def test_own_speaker_only_complete_ticks_and_no_cross_talk_in_lookahead():
    rows = [
        line(0.01, 0.81, "um"),
        line(0.93, 1.2, "yes", "B"),
        line(1.2, 2.4, "no"),
        line(2.41, 2.7, "(pause 0.29)", "B"),
        line(2.89, 3.24, "<laugh>"),
        line(3.30, 3.51, "it"),
        line(3.60, 4.80, "um"),
    ]
    assert data.spans(rows, "A", 60) == [(15, 30, 0, 0), (37, 40, 0, 1)]
    assert data.spans([line(0, 0.56, "yes"), line(0.72, 1.12, "me", "B")], "A", 15) == [
        (0, 7, 0, 0)
    ]


def test_guard_invalid_timestamps_and_duplicate_pretraining_identity():
    for start, end in ((-0.3, 1), (2, 1), (0, float("nan"))):
        with pytest.raises(ValueError):
            data.spans([line(start, end, "um")], "A", 12)
    assert data.unseen(["A_1", "B_1"], {"A_2"}, expected=1) == ["B_1"]
    with pytest.raises(ValueError):
        data.unseen(["A_1", "B_1", "B_2"], {"A_2"}, expected=2)


def test_duration_support_and_ties_never_count_an_unmatched_positive():
    ticks = np.array([5, 5, 6, 9, 3])
    target = np.array([1, 0, 0, 1, 0])
    value = np.array([0.6, 0.6, 0.1, 0.4, 0.3])
    assert data.matched(ticks, target, value, tolerance=1) == (2, 0.75)
    assert data.matched(ticks, target, value, tolerance=0) == (1, 0.5)
    assert data.matched(ticks, target * 0, value, tolerance=1) == (0, None)
