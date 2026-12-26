import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def alignment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("v6_focus_align")


def test_blanks_and_repeated_letters_are_kept_separate(alignment):
    tokens = [0, 1, 0, 1, 2, 0, 3, 3, 0]
    scores = np.eye(4)[tokens] * 8
    best = alignment.viterbi(scores, np.array([1, 1, 2, 3]))
    assert best.tolist() == [0, 1, 2, 3, 5, 6, 7, 7, 8]
    intervals, guessed = alignment.spans(scores, {"L": 1, "|": 2, "A": 3}, ["ll", "a"])
    assert len(intervals) == len(guessed) == 2
    assert guessed[0][0] == "ll" and guessed[1][0] == "a"
    (a, b), (c, d) = intervals
    assert 0 <= a < b <= c < d <= len(scores)


def test_invalid_transcripts_or_infeasible_timing_fail_closed(alignment):
    with pytest.raises(ValueError):
        alignment.viterbi(np.eye(2), np.array([1, 1]))
    with pytest.raises(ValueError):
        alignment.viterbi(np.eye(2), np.array([0]))
    with pytest.raises(ValueError):
        alignment.viterbi(np.eye(2), np.array([1, 2, 3]))
    with pytest.raises(ValueError):
        alignment.viterbi(np.full((5, 2), np.nan), np.array([1]))


def test_blank_separators_allocate_local_intervals(alignment):
    logits = np.eye(4)[[0] * 8 + [2, 3, 1, 0, 3, 2] + [0] * 22]
    boundaries, recognized = alignment.spans(logits, {"A": 2, "|": 1, "L": 3}, ["al", "la"])
    assert [w[0] for w in recognized] == ["al", "la"]
    assert boundaries[1][1] < len(logits) - 8
    assert boundaries[0][0] < 9
